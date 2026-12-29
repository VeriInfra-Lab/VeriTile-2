import bench.tilelang.deepep_v1.GeneratedK24Patched
import bench.tilelang.deepep_v1.NestedNoLoopReach

/-! # #2597 K24: from the thread run toward runs of the generated launch (stacked)

`k24_wrap_claim` is signed: data row 478 of `documents/dist/FrozenStatements.tsv` (owner list 87
item 3, 2026-12-29). Every other theorem of this module is unsigned.

- DL-130 discharged from the F10/F10b per-thread fill library: `clear_contract_lookup`,
  `clear_run`, `genK24P_clears_after` (under `plan128 v`, the four clears run at every state, keep
  the bindings, zero the thread's share and leave every other cell unchanged), and
  `genK24P_thread_run_fill` (`genK24P_thread_run` with no premise left).
- `genK24P_start_some`: only the 128 threads of each rank, under their own warp index, start.
- Run reachability, for every launch: `PCReach`, `OccReach`, `run_reach` (every program state
  and every occurrence of a run comes from the agents' own reachable program states).
- `Stage`, `genK24P_stage`: every reachable program state of a generated thread is one of the
  stages of `genK24P_thread_run_fill`, or the error state of a refused load.
- `genK24P_run_events`, `genK24P_run_reads_no_extra`: in every run, every issued occurrence is a
  generated event of a thread `tx < 128` of a rank `r < N`, and none reads an extra cell.
- Option (a) of the frame question, event half only (UNSIGNED; drop it if the owner picks (b) or
  (c)): `genK24P_frame_events`, every write access of an issued occurrence is to a
  `barrier_signal` word. Round 7 adds the segment half and states both halves as `genK24P_frame`.
- The patched-220 load after F1c (#2804, DL-155): `loadValue_word`, `genK24P_ld_word_ok` (a
  counting-view word below `2^32` loads and the thread continues to the finish),
  `loadValue_word_big`, `genK24P_ld_word_big`, `genK24P_error_stuck` (at or above `2^32` the
  thread stops in an error state), and `genK24P_word_no_wrap` (the word release does not wrap
  at `2^32`), `word_count_int`, `genK24P_word_release_blocked` (a word that holds an `.int` cell
  blocks the `DD:208` release). The round-5 statement `genK24P_ld_nat_error` (every natural-number cell refused)
  no longer holds after F1c and is dropped.
- Step 3, the event half of DRF: `genK24P_group_events`, `genK24P_run_no_delivery` (no transfer
  is pending or delivered in any run), `genK24P_event_atomic`, `genK24P_events_atomicFor` (two
  event accesses of a run to one cell are always atomic for each other, so no such pair is a
  data race), and `genK24P_word_hb` (the word release happens before the load that reads from
  it, `genK24P_word_edge`).

- Round 7. Segment footprints: `FootIn`, `OwnCell`, `SegOwn` and `segOwn_start`, `segOwn_clears`,
  `segOwn_tail`, `segOwn_wb`, `segOwn_nil` (every ready stage of `Stage` carries `SegOwn`), and
  `genK24P_run_segments` (every segment of every run touches only its thread's own cells). DRF:
  `ownCell_unique`, `ownCell_not_word`, `genK24P_event_cells`, `genK24P_occ` and `genK24P_drf`
  (the generated launch is DRF from every state). The frame, option (a), both halves:
  `genK24P_frame` (UNSIGNED; drop it if the owner picks (b) or (c)). Piece 3, first half:
  `genK24P_word_writer` (the only writer of a word is its `DD:208` release). Pieces 1 and 2 are
  the named premises `K24WordInitCounting` and `K24WordInitBound` until F19 lands, with
  `genK24P_released_word_ok`.

- Round 8. The segment frame at every cursor, with no scoping premise: `genK24P_seg_frame` (the
  `frame` field of `Nested.walk_sound_lib`; only `within` needs scoped names). The event frame:
  `fire_cell`, `fireGroup_cell`. The run invariant `K24Inv` (`ThreadInv` per thread, by phase
  `StPre`/`StPost`), `k24Inv_initial`, `k24Inv_step`, `genK24P_run_inv`. Piece 3:
  `genK24P_word_once` (at most one occurrence of a run writes a word), `genK24P_word_value` (a
  word holds its start value before its writer's release and the start value plus one after),
  `genK24P_load_cell` (at the patched-220 load the cell holds the start value, or the start value
  plus that one release). The barrier count under the named premise `K24CounterInit` (the
  rendezvous counter starts at `0`; the generated launch takes it from the environment):
  `CInv`/`PInv` by phase `StA`/`StB`/`StM`, `count_bound`, `value_c0`, `wait2_all_released`,
  `genK24P_run_cinv`, `genK24P_writer_released`, and `genK24P_load_ok` (at the load the cell
  holds the start value plus the one release, the load succeeds and the thread finishes).

- Round 9. The per-thread map onto `repairedK24Launch`: `eRel_hand_event`, `hand_barrierArrive`
  (the `DD:208` release arrival is the hand `.barrierArrive` event), `handPC` and
  `genK24P_handPC` (each thread's hand image `.zeroCtrl`/`.barrierArrive`/`.barrierWait`/done,
  read off `StPre`/`StPost`), `genK24P_hand_wait` (under `K24CounterInit`, a thread past its
  `DD:208` return has every thread of every rank released: the hand threshold is reached). The
  load without `K24CounterInit`: `genK24P_load_any` (start value or start plus one, the load
  succeeds either way; needs `N ≤ 128`). The frame with the three kinds of written cells named
  (owner list 80 item 6 (a)): `genK24P_frame_three`. Toward `¬ Fault`: `seg_some_of_emit`,
  `stage_ready_runs`. `SoundLaunch` fields: `genK24P_nestedPath`, `genK24P_uniqueThreadPath`
  (via `genK24P_program_owner`, `within_self`), `genK24P_pidLength` (under the named premise
  `K24GridRank`), `genK24P_groups_within` (the actor half of `groups` on reachable groups).
  Round 15 (#2804 F21): the word release is its own singleton group before the release arrival,
  so the earlier refutation of `groups` (`genK24P_groups_refuted`, `genK24P_not_soundLaunch`)
  no longer holds and is removed; `genK24P_groups_reach` proves `groups` at reachable program
  states, and the candidate `k24Wrap_groups` proves it for the wrapper at every state.

- Round 10. The last stage's segment: `FinS` now records an empty cursor with no write-back
  (`SyncRest` carries `pending = none`), and `fin_seg_run`, `stage_ready_run` (every ready stage
  runs). The segment step: `stage_segOwn`, `ownCell_accessible`, `genK24P_noInit`,
  `not_inFlight_noInit`, `genK24P_seg_step`. Each wait fires or is blocked: `single_bump_fires`,
  `single_wait`, `single_load`, `rel_fires` (under the new named premise `K24SignalSymm`:
  `barrier_signal` on the symmetric heap), `genK24P_wait_fires_or_blocked`. No error state:
  `run_snoc`, `run_prefix_ind`, `genK24P_no_err`. `¬ Fault` over runs: `genK24P_not_fault`. The
  progress measure: `StageE` (the stages with their depth), `stageE_next`, `stageE_fire`, `cnt`,
  `EInv`, `genK24P_run_einv` (each thread's depth is its number of steps), `value_cnt`,
  `genK24P_bump_add`, `filter_len_ge`, `blocked_singleton`, `genK24P_word_nat`, `genK24P_live`
  (deadlock freedom), `run_append` and `genK24P_completes` (`Completes`). All under pieces 1 and 2,
  `K24SignalSymm` and `N ≤ 128`; none needs `K24CounterInit`. The per-step image:
  `HandEdge`, `handImg`, `chainPos`, `zero_path`, `chain_path`, `handImg_mono`,
  `genK24P_step_image` (every step moves each thread's hand image along `k24Next` edges of the
  hand rank program), `genK24P_run_image`.

- Round 11. The fold onto the hand model (unsigned). Hand side: `posPC`, `posPC_chain`,
  `chainPos_posPC`, `chainPos_le`, `edge_mono`, `path_mono`, `hand_initial_pc`, `hand_arrived`,
  `hand_edge_run` (one hand edge is a two-step hand run), `hand_path_run`, `hand_move` and
  `hand_targets` (every chain assignment of the rank agents in which a rank at `.done` has every
  rank past its arrival is reached by a run of `repairedK24Launch`). Generated side:
  `stageE_ready7`, `stageE_wait7`, `winv_step`, `genK24P_run_winv` (a thread past depth 7 has
  issued its `DD:208` return), `genK24P_done_tokW`. The fold: `rankPos` (the least chain
  position of the 128 thread images of a rank), `rankPos_le`, `le_rankPos`, `img3_none`,
  `img_ge2`, **`genK24P_fold`** (under `K24CounterInit`: every state of every generated run maps
  to a state of a `repairedK24Launch` run with each rank agent ready at its folded image) and
  `genK24P_rank_step_image` (each step moves each folded image along hand edges).
  **`genK24P_completes_fold`**: the completing race-free generated run folds to a hand run with
  every rank at `.done`, which completes race-free by the hand-model `k24_canCompleteFromEveryPrefix`
  and `repairedK24_drf`. `localNext`: `sameLocal_symm'`, `nested_nextLocal` (from
  `Nested.next_determine_lib`, and a failing walk fails in every agreeing state),
  `genThreadsP_some`, **`genK24P_localNext`** (the `localNext` field, every fill plan).
  `rosters`: `grp` (the group a thread fires at each depth), `ownL`, `ownL_succ`, `grp_actor`,
  `grp_ready`, `grp_wait`, `OInv`, `oinv_step`, `genK24P_run_oinv` (each thread's entries of the
  trace are its own trace after its number of steps), `grp_late`, `ownL16_eq`, `ownL_prefix`,
  the named roster premise `K24Roster` (`env.roster`: the rendezvous counter of `DD:208` has the
  `128 N` threads as roster, each rank's block phase object its 128 threads, both start at `0`),
  `own_disc` and **`genK24P_rosters`** (the `rosters` field, under `K24Roster` and
  `K24CounterInit`).

- Round 12. The scoped `footprints` field. `SegFoot` is the old `SegOwn` (own cells only), and
  `SegOwn` now also carries the segment's `FootprintSound`, so every ready stage has it. Scoped
  cursors use `segFS_scoped` (`Nested.program_sound_lib`, the per-thread form of
  `Nested.threadLaunchAt_footprints`), with the names scoped along the stages (`scoped_frame0`,
  `scoped_frame1P`, `scoped_cons_int`, `scoped_acq` in `GeneratedK24Patched`; `genK24P_dd201` and
  `Dd208Tail` now also state the scoped names of the `DD:208` and return cursors). Cursors with
  no statement and an identity local prefix use `segFS_nil`, with no names premise
  (`genK24P_dd201`, `Dd208Tail` and `SyncRest` now state that identity), and `segOwn_fin`.
  **`genK24P_footprints_reach`** (every cursor an agent reaches from its start),
  `genK24P_run_footprints` (every cursor held in a state of a run), `genK24P_footprints_idle`
  (agents that never start, every cursor) and `stage_footprints`. The memory part of the fold:
  **`genK24P_fold_words`** (the hand run of the fold from the same `σ` leaves every
  `barrier_signal` word at its start value `n`; the generated word is `n` before its writer's
  `DD:208` release and `n + 1` after it, in particular once the writer rank's folded image is past
  `.barrierArrive`; `word_not_ctrl`, `img2_tokR`), **`genK24P_fold_ctrl`** (in that hand run a rank
  whose folded image is past `.zeroCtrl` has every control word `ctrlAddr s r slot` at
  `.of .nat 0`, each the generated cell `[0, s]`; every other hand cell keeps its start value) and
  `genK24P_ctrl_cleared` (the generated thread `s / v % 128` clears that cell to `zeroCell`).

- Round 13. The write-set split: `SegOwn` now also states that the segment writes only
  thread-local cells (`LocCell`, `SegLoc`) or is the clearing segment (`SegZero`: every run leaves
  the thread's share at `zeroCell`), and `Q2` carries `SegZero` (`seg_run_after`,
  `segZero_clears`; `segIn_flat`, `segLoc_flat`, `wb_loc`, `effect_loc`, `footIn_mono`; `segOwn_clears`
  takes `tx < 128`). The generated control-cell run invariant: `PastClears` (the thread issued
  its `DD:208` arrival, waits at it, or finished), `CtrlInv`, `locCell_not_cleared`,
  `cleared_not_word`, `ready_keeps_zero`, `stPre_ready_next`, `ctrlInv_initial`, `ctrlInv_step`
  and **`genK24P_run_ctrl`** (once a thread is past its clears its share holds `zeroCell` and keeps
  it; every cell that is no thread's own cell and not in `barrier_signal` keeps its start value).
  The postcondition at `C = 1`: `cleared_ctrl_c1`, **`genK24P_post_c1`** (every complete run ends
  with every hand control word at `zeroCell` and every other cell outside `barrier_signal` and the
  thread-local cells at its start value) and **`genK24P_post_transfer_c1`** (against any complete
  hand run from the same state: the hand run meets `AfterNotifyCachedDispatchFrame`, the two final
  memories agree outside the control words, `barrier_signal` and the thread-local cells, and the
  hand `.of .nat 0` corresponds to the generated `zeroCell`). Toward the converse of the fold,
  without F21: `genK24P_clear_step` (a thread ready at its clearing cursor can always take that
  step, and is then past its clears with its share at `zeroCell`).

- Round 14. The value map: `natOfIntCell` (a non-negative `int` cell `n` is the hand cell
  `.of .nat n`, every other cell is itself; `natOfIntCell_zeroCell`, `natOfIntCell_ofNat`), and
  `zeroCell_ne_nat0` (the two zeros are different cells, and `zeroCell` reads as no `nat`, so the
  map is needed); `ctrlNat` reads the generated memory through the map on the hand control words.
  `numRanks` of the final state: the named premise `NumRanksCells` (the environment's cell writes
  keep `numRanks`; the generated launch takes its `cells` from `env`, and `CellWrites` does not
  constrain `numRanks`), met by the hand `notifyCellWrites` (`numRanksCells_notify`);
  `fire_numRanks`, `fireGroup_numRanks`, `genK24P_step_numRanks` (a segment by its `confined`
  field at a reachable cursor) and **`genK24P_run_numRanks`**. With both:
  **`genK24P_post_mapped_c1`** (every complete generated run at `C = 1` ends in a memory that,
  read through the map, meets the unsigned hand-model `AfterNotifyCachedDispatchFrame N σ`) and
  **`genK24P_post_transfer_mapped_c1`** (that memory has the hand run's `numRanks` and agrees with
  the hand final memory on every cell outside `barrier_signal` and the thread-local cells).
  The clearing block of a rank: `step_pc_other`, `pastClears_step_other`,
  `genK24P_clear_block_k` and **`genK24P_clear_block`** (from a reachable state in which all 128
  threads of rank `r` are ready at their clearing cursor, their 128 clearing steps run and leave
  every thread past its clears with its share at `zeroCell`; reaching that state is a premise).
  CANDIDATE section (prep for owner option (d), no claim): the reachable-cursor wrapper
  `K24RPC`, `k24WrapLaunch`, `k24Wrap_footprints` (the `footprints` field of the wrapper at every
  cursor), `k24Wrap_step_sim`, `k24Wrap_run_sim` (every wrapper run is simulated by a generated
  run with the same machine) and `k24Wrap_post_mapped_c1`.

- Round 16. The generated side of the control words in the fold: `genK24P_pastClears_of_img` (a
  thread whose hand image is past `.zeroCtrl` is past its clears), `genK24P_ctrl_mem` (for
  `0 < C`, a rank whose folded image is past `.zeroCtrl` has every generated control cell
  `ctrlAddr s r slot` at `zeroCell`, from `genK24P_run_ctrl`) and `genK24P_fold_ctrl_mem`
  (`genK24P_fold_ctrl` with that generated side). CANDIDATE section (owner option (d), no claim):
  the wrapper's other fields stated one by one (`k24Wrap_localNext`, `k24Wrap_pidLength`,
  `k24Wrap_nestedPath`, `k24Wrap_uniqueThreadPath`, `k24Wrap_rosters`), `k24Wrap_drf`, the
  ownership invariant `K24Own`, the reverse simulation from generated runs to wrapper runs
  (`k24Wrap_step_rev`, `k24Wrap_run_rev`, `k24Wrap_run_rev_initial`), `k24Wrap_fault_transfer`
  and `k24Wrap_not_fault`, and `k24Wrap_completes` (the converse transfer of
  `genK24P_completes`). `SoundLaunch`, `Safe` and `ImplementsAll` are not assembled.

- Round 17. The converse of the fold for chain positions `≤ 2`: `run_preserve`, `run_each`
  (blocks of agent steps, one agent after another), the per-thread blocks `genK24P_arrive` (the
  `DD:201` arrival), `genK24P_wait1` (the `DD:201` wait, once all `128 N` arrivals are in),
  `genK24P_to_rel` (clearing segment and word release) and `genK24P_rel` (the release arrival),
  **`genK24P_unfold`** (every assignment of chain positions `≤ 2` to the ranks is the fold of a
  generated run) and **`genK24P_fold_converse`** (with `hand_targets`). The postcondition for
  every `0 < C`: **`genK24P_post`** and **`genK24P_post_transfer`** (outside the generated cleared
  shares; on an extra cell, `1 < C`, the generated memory holds `zeroCell` and the hand memory
  keeps its start value). CANDIDATE, PENDING THE OWNER'S CHOICE (owner option (d), not a ledger
  claim): `k24Wrap_soundLaunch_candidate`, the wrapper's fields assembled into one `SoundLaunch`
  value under the named premises. `Safe` and `ImplementsAll` are not assembled.

- Round 18. The rank-local finish block: `run_hist`, `genK24P_c0_ge2` (counter 0 at
  `2 (128 N)` once every arrival is in), `genK24P_phase_ge` (a rank's block phase counter at 128
  once its 128 patched-221 arrivals are in), the per-thread blocks `genK24P_rel_q3`,
  `genK24P_fin_q4` (the patched-220 load), `genK24P_fin_sync` (the patched-221 arrival),
  `genK24P_fin1` (from the `DD:208` return cursor to the patched-221 return) and `genK24P_fin2`
  (the return and the finish), `genK24P_all_q3`, **`genK24P_finish_block`** and
  **`genK24P_rank_finish`** (the 128 threads of one rank run to their finish by their own steps).
  **`genK24P_unfold3`** and **`genK24P_fold_converse3`**: the converse of the fold for every chain
  assignment the hand model reaches, mixing positions 2 and 3. Hand states with a rank agent
  between the two steps of a hand edge: `posPC_emits`, **`hand_mid_targets`** (the hand model
  reaches them, with the memory and trace of the ready state) and `genK24P_fold_converse_mid`.
  The value-map bridge for every `0 < C`: `genK24P_post_mapped` and `k24Wrap_post_mapped`.
  CANDIDATE, PENDING THE OWNER'S CHOICE (owner option (d), not a ledger claim):
  `k24Wrap_implementsAll_candidate`, `ImplementsAll` for the wrapper for every `0 < C` with the
  hand frame read through `ctrlNat`.

- Round 19. Hand states with a rank agent at an inner `.zeroCtrl s slot` position, ready or
  mid-edge: `AtChain` (the hand positions at a chain position), `atChain_pos`, `atChain_emits`,
  `zero_prefix` (a prefix of `zero_path`), **`hand_inner_targets`** (moved by `hand_path_run`),
  `hand_mid_of`, `hand_inner_mid_targets` and **`genK24P_fold_converse_inner`** (the converse of
  the fold at every hand position of a reachable chain assignment; the chain positions match, the
  memory of the hand state is not matched). The footprint of the value map: `ctrlNat_numRanks`,
  `ctrlNat_context`, **`ctrlNat_footprint`** (a cell that `ctrlNat` changes is a hand control
  word holding a non-negative `int`), `natOfIntCell_inj_int`, `natOfIntCell_collide`,
  **`ctrlNat_inj`** (injective on memories whose control words hold `int` cells), `zeroCell_int`
  and `genK24P_ctrlNat_inj` (no information lost on complete generated runs). The postcondition
  without the value map: `genK24P_post_upToZero` and `k24Wrap_post_upToZero`. CANDIDATE,
  PENDING THE OWNER'S CHOICE (owner option (d), not a ledger claim):
  `k24Wrap_implementsAll_upToZero_candidate`, which does not mention `ctrlNat`.
- Round 20 (owner list 81 items 12–14: option (d), `ctrlNat` as a definition, the four
  environment premises named). `K24ExtraCleared` (the extra cleared cells of `1 < C`),
  `genK24P_extraCleared`, **`k24Gen_to_wrap_sim`** (every generated run is matched by a wrapper
  run with the same schedule and final machine; complete when the generated run is) and
  **`k24_wrap_claim`**, the sign-package candidate: `ImplementsAll` for the wrapper with the hand
  frame read through `ctrlNat` and the extra cells at the int32 zero, and `Completes`. The
  stronger companion `k24_wrap_claim_upToZero` (the up-to-zero postcondition in place of
  `ctrlNat`, vacuity review 8056356864) and `zeroCell_region` (`zeroCell` is the same int32 zero
  for all four slots). The closed witness `k24_wrap_claim_witness` (`k24WitnessEnv`,
  `k24WitnessEnv_roster`: two ranks, two channels, the all-zero state). UNSIGNED, not a ledger
  claim.

Owner-choice dependencies of the candidates (round 19). No hypothesis of
`k24Wrap_soundLaunch_candidate`, `k24Wrap_implementsAll_candidate` or
`k24Wrap_implementsAll_upToZero_candidate` encodes a pending owner choice. Each hypothesis (`hN`,
`hσ`, `hcount`, `hN128`, `hC`, `hg`, `hro`, `hinit`, `hw`, `hnum`, `h1`, `h2`, `hsym`) is a named
premise of a field or of the postcondition, so none of them encodes one of the three pending
choices below (option (d), `footprints`/`groups`, `ctrlNat`). Seven of them are environment or
start-state premises, which owner list 81 item 12 (option (a)) and owner list 80 item 8 keep as
named premises, each with a draft limits row in the K24 sign package (round 20): `hsym` is
`K24SignalSymm` (draft DL-168), `hg` is `K24GridRank` (draft DL-169), `hro` is `K24Roster` (draft
DL-170), `hw` is `NumRanksCells` (draft DL-171), and `hinit`, `h1` and `h2` are `K24CounterInit`,
`K24WordInitCounting` and `K24WordInitBound` (DL-167, declared). The others (`hN`, `hσ`,
`hcount`, `hN128`, `hC`, `hnum`) fix the launch shape. The three pending choices sit in the
conclusions:
1. Option (d): the launch argument `k24WrapLaunch v env σ₀ C N` of `SoundLaunch` and
   `ImplementsAll`, in place of the generated launch `genK24NLaunch (plan128 v) env σ₀ C N`.
2. `footprints` and `groups` at cursors no agent reaches: the program-state type `K24RPC` of the
   wrapper (each state carries a `PCReach` proof). The fields `footprints := k24Wrap_footprints`
   and `groups := k24Wrap_groups` of `k24Wrap_soundLaunch_candidate` rely on it, and both
   `ImplementsAll` candidates take their `Safe` part from that value.
3. `ctrlNat`: only the postcondition argument
   `fun f => AfterNotifyCachedDispatchFrame N σ (ctrlNat N f.mem)` of
   `k24Wrap_implementsAll_candidate`. `k24Wrap_soundLaunch_candidate` and
   `k24Wrap_implementsAll_upToZero_candidate` do not mention it.

Not proved here: pieces 1 and 2,
`K24SignalSymm`, `K24CounterInit` and `K24GridRank` (named premises), `K24Roster` and
`NumRanksCells` (named premises); the `footprints` field of the generated launch itself at cursors
no agent reaches (`SoundLaunch.footprints` quantifies over every cursor; the candidate wrapper
meets it instead); `ImplementsAll` for the wrapper with the literal hand frame (the generated
zero cell is an int32 cell). No
`SoundLaunch` or `ImplementsAll` statement is claimed: the candidate wrapper values wait for the
owner's choice. -/

namespace VeriTile.Bench.DeepEP.GeneratedK24Sim
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK24 VeriTile.Bench.DeepEP.GeneratedK24Patched
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- The clear contract in a frame that binds the control tensor anywhere. -/
theorem clear_contract_lookup (v C N r tx : Nat) {region : String}
    (hreg : region ∈ ["channel_start_offset", "channel_end_offset", "channel_head_idx",
      "channel_tail_idx"]) (f : Expr.Frame)
    (hf : f.names.lookup (Name.mkSimple region) = some (.region (ctrlView C N r region))) :
    contractFor (genArgsP C N r tx).worker.toContext f (clearCall (Name.mkSimple region))
        (genArgsP C N r tx).worker.agent (genLibP (plan128 v) C N r tx) =
      .ok (Ops.threadClearContract (genAgent r tx) (ctrlView C N r region) 0 128 v) := by
  rw [ScaleArgs.worker_agent, genArgsP_agent]
  obtain ⟨c, hc, hcon, hop⟩ : ∃ c, (clearCall (Name.mkSimple region)).tileOpAt
      (genArgsP C N r tx).worker.mode = .ok c ∧ c.contract = `T.clear ∧
      c.operand? `buffer = some (.ident (Name.mkSimple region)) := ⟨_, rfl, rfl, rfl⟩
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hreg
  simp only [contractFor, hc, bind, Except.bind, genLibP, hcon, Ops.threadLibraryAt,
    Ops.threadClearBuilder, hop, regionOperand, hf]
  rcases hreg with rfl | rfl | rfl | rfl <;> rfl

/-- The four control tensors. -/
def ctrlRegions : List String :=
  ["channel_start_offset", "channel_end_offset", "channel_head_idx", "channel_tail_idx"]

/-- Thread `tx` may clear its share of each control tensor (the DL-130 `ThreadFillOk`). -/
theorem threadFillOk_ctrl {tx : Nat} (htx : tx < 128) (C N r : Nat) (region : String) :
    Ops.ThreadFillOk (genAgent r tx) (ctrlView C N r region) (zeroCell C N r region) 0 128 := by
  rw [genK24P_threadFillOk_iff htx]
  exact ⟨rfl, rfl, ViewName.visible_global _ _ _ _⟩

/-- One clear runs in a frame that binds its tensor: memory becomes the thread's share overlay. -/
theorem clear_run (v C N r tx : Nat) (htx : tx < 128) {region : String} (hreg : region ∈ ctrlRegions)
    (f : Expr.Frame)
    (hf : f.names.lookup (Name.mkSimple region) = some (.region (ctrlView C N r region))) :
    ∃ m, (Ops.threadClearContract (genAgent r tx) (ctrlView C N r region) 0 128 v).run f.memory =
        some m ∧
      (Exec.invokeFx (genArgsP C N r tx).worker (clearCall (Name.mkSimple region))
        (genLibP (plan128 v) C N r tx)).run f = .ok {f with memory := m} := by
  have hk := clear_contract_lookup v C N r tx hreg f hf
  obtain ⟨m, hm⟩ := Option.isSome_iff_exists.1 (by
    rw [Ops.Contract.run_eq_some_of_pre _ (threadFillOk_ctrl htx C N r region)]; rfl :
    ((Ops.threadClearContract (genAgent r tx) (ctrlView C N r region) 0 128 v).run f.memory).isSome)
  refine ⟨m, hm, ?_⟩
  simp only [clearCall] at hk
  simp only [Exec.invokeFx, clearCall, hk, bind, Except.bind, Exec.applyContract, hm, pure,
    Except.pure]

/-- The cells thread `tx` of rank `r` clears: its share of each control tensor. -/
def ClearedBy (v C N r tx : Nat) (q : Addr) : Prop :=
  ∃ region ∈ ctrlRegions, q ∈ Ops.fillShare (ctrlView C N r region) 0 128 v tx

/-- The four control tensors are bound. -/
def CtrlBound (C N r : Nat) (names : List (Name × Expr.Scalar)) : Prop :=
  ∀ region ∈ ctrlRegions, names.lookup (Name.mkSimple region) = some (.region (ctrlView C N r region))

private theorem share_read {v C N r tx : Nat} {region : String} {σ σ' : DistState}
    (h : (Ops.threadClearContract (genAgent r tx) (ctrlView C N r region) 0 128 v).run σ = some σ')
    (q : Addr) : σ'.cell q =
      if q ∈ Ops.fillShare (ctrlView C N r region) 0 128 v tx then zeroCell C N r "channel_start_offset"
      else σ.cell q := by
  have := Ops.threadFillContract_read h q
  simpa [Ops.agentThread?, genAgent] using this

/-- **DL-130, discharged (F10/F10b).** At a `DD:208` cursor that binds the four control tensors,
the four clears run under the plan `plan128 v`, for every state: the run keeps the bindings, writes
the zero into the thread's share of each tensor, and leaves every other cell unchanged. -/
theorem genK24P_clears_after (v C N r tx : Nat) (htx : tx < 128) {p2 : Cursor}
    (ht : p2.todo = k24PTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hb : CtrlBound C N r p2.names) (σ : DistState) :
    ∃ f, p2.after (genArgsP C N r tx).worker σ (genLibP (plan128 v) C N r tx) = .ok f ∧
      f.names = p2.names ∧ ∀ q,
        (ClearedBy v C N r tx q → f.memory.cell q = zeroCell C N r "channel_start_offset") ∧
        (¬ ClearedBy v C N r tx q → f.memory.cell q = σ.cell q) := by
  have hl : p2.localPrefix = .ok k24Clears := by
    simp only [Cursor.localPrefix, Cursor.code, ht, hsig]; rfl
  obtain ⟨m1, e1, r1⟩ := clear_run v C N r tx htx (region := "channel_start_offset") (by simp [ctrlRegions])
    (p2.frame σ) (hb _ (by simp [ctrlRegions]))
  obtain ⟨m2, e2, r2⟩ := clear_run v C N r tx htx (region := "channel_end_offset") (by simp [ctrlRegions])
    {p2.frame σ with memory := m1} (hb _ (by simp [ctrlRegions]))
  obtain ⟨m3, e3, r3⟩ := clear_run v C N r tx htx (region := "channel_head_idx") (by simp [ctrlRegions])
    {p2.frame σ with memory := m2} (hb _ (by simp [ctrlRegions]))
  obtain ⟨m4, e4, r4⟩ := clear_run v C N r tx htx (region := "channel_tail_idx") (by simp [ctrlRegions])
    {p2.frame σ with memory := m3} (hb _ (by simp [ctrlRegions]))
  refine ⟨{p2.frame σ with memory := m4}, ?_, rfl, fun q => ?_⟩
  · simp only [Cursor.after, Cursor.effect, hl, hpend, LocalWord.writeback, Fx.seq, Fx.ok, k24Clears,
      Exec.stmtsFx]
    have hs : ∀ n, Exec.stmtFx (genArgsP C N r tx).worker (clearCall n) (genLibP (plan128 v) C N r tx) =
        Exec.invokeFx (genArgsP C N r tx).worker (clearCall n) (genLibP (plan128 v) C N r tx) :=
      fun _ => rfl
    simp only [hs]
    rw [show (Except.ok (p2.frame σ) >>= fun f => _) = _ from rfl]
    simp only [bind, Except.bind] at r1 ⊢
    rw [r1]
    simp only [bind, Except.bind] at r2 ⊢
    rw [r2]
    simp only [bind, Except.bind] at r3 ⊢
    rw [r3]
    simp only [bind, Except.bind] at r4 ⊢
    rw [r4]
  · have h1 := share_read e1 q
    have h2 := share_read e2 q
    have h3 := share_read e3 q
    have h4 := share_read e4 q
    have hc : ClearedBy v C N r tx q ↔
        q ∈ Ops.fillShare (ctrlView C N r "channel_start_offset") 0 128 v tx ∨
        q ∈ Ops.fillShare (ctrlView C N r "channel_end_offset") 0 128 v tx ∨
        q ∈ Ops.fillShare (ctrlView C N r "channel_head_idx") 0 128 v tx ∨
        q ∈ Ops.fillShare (ctrlView C N r "channel_tail_idx") 0 128 v tx := by
      simp [ClearedBy, ctrlRegions]
    simp only [Cursor.frame] at h1 h2 h3 h4 ⊢
    rw [hc, h4, h3, h2, h1]
    by_cases a1 : q ∈ Ops.fillShare (ctrlView C N r "channel_start_offset") 0 128 v tx <;>
    by_cases a2 : q ∈ Ops.fillShare (ctrlView C N r "channel_end_offset") 0 128 v tx <;>
    by_cases a3 : q ∈ Ops.fillShare (ctrlView C N r "channel_head_idx") 0 128 v tx <;>
    by_cases a4 : q ∈ Ops.fillShare (ctrlView C N r "channel_tail_idx") 0 128 v tx <;>
    simp [a1, a2, a3, a4]

/-- The bindings of a `DD:208` cursor reached from the launch start include the control tensors. -/
theorem ctrlBound_of (C N r : Nat) {names : List (Name × Expr.Scalar)}
    (h : ∀ region ∈ ["channel_start_offset", "channel_end_offset", "channel_head_idx",
      "channel_tail_idx"], names.lookup (Name.mkSimple region) = some (.region (ctrlView C N r region))) :
    CtrlBound C N r names := h

/-- **The thread run with the DL-130 premise discharged.** Under the fill plan `plan128 v`, thread
`tx < 128` of rank `r < N` runs from the launch start through `DD:201`, the four clears, `DD:208`,
patched 219–221 and the finish, at every state, with no premise on the clears. -/
theorem genK24P_thread_run_fill (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N r tx : Nat} (hr : r < N) (hN : N < int32Limit) (htx : tx < 128) (hσ : σ₀.numRanks = N)
    (hcount : 128 * N < 2 ^ 31) :
    (genK24NLaunch (plan128 v) env σ₀ C N).start (genAgent r tx) =
        some (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])) ∧
    (genK24NLaunch (plan128 v) env σ₀ C N).program (genAgent r tx) = progP (plan128 v) C N r tx ∧
    ∀ σ, ∃ k1, (progP (plan128 v) C N r tx).next
        (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])) σ =
      .emitGroup ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ1, ∃ k2, (progP (plan128 v) C N r tx).next (.ok p1) σ1 =
        .emitGroup ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (128 * N) .plain, .noValue⟩
          [] k2 ∧
      ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ ∀ σ2, Dd208Tail (plan128 v) C N r tx 0 p2 σ2 := by
  refine ⟨genK24P_start _ env hr hN htx hσ, genK24P_program _ env σ₀ hr htx, fun σ => ?_⟩
  obtain ⟨k1, e1, h1⟩ := genK24P_dd201 (plan128 v) C r tx hr htx hcount σ σ₀
  refine ⟨k1, e1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, h2⟩ := h1 vs
  refine ⟨p1, hp1, fun σ1 => ?_⟩
  obtain ⟨k2, e2, h3⟩ := h2 σ1
  refine ⟨k2, e2, fun ws => ?_⟩
  obtain ⟨p2, hp2, ht, hsig, hpend, hterm, hv, hkey, hc, hph, hw, l1, l2, l3, l4, hb, hsc⟩ := h3 ws
  refine ⟨p2, hp2, fun σ2 => ?_⟩
  obtain ⟨f, hf, -⟩ := genK24P_clears_after v C N r tx htx ht hsig hpend (ctrlBound_of C N r hb) σ2
  exact genK24P_dd208_tail _ C r tx 0 hr p2 ht hsig hpend hterm hv hkey hc hph hw l1 l2 l3 l4 σ2 f hf
    hsc

/-- Only the 128 threads of each rank `r < N`, under their own warp index, start. -/
theorem genK24P_start_some {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState}
    {C N : Nat} {a : Agent} {pc : Except String Cursor}
    (h : (genK24NLaunch plan env σ₀ C N).start a = some pc) :
    ∃ r tx, r < N ∧ tx < 128 ∧ a = genAgent r tx := by
  simp only [genK24NLaunch, Nested.threadLaunch, genK24P_uniform N] at h
  simp only [Scale.threadLaunchAt, threadLaunch, Option.map_eq_some_iff] at h
  obtain ⟨x, hx, -⟩ := h
  unfold genThreadsP at hx
  split at hx
  · rename_i r w tx
    split at hx
    · rename_i hc
      obtain ⟨h1, h2, rfl⟩ := hc
      exact ⟨r, tx, h1, h2, rfl⟩
    · cases hx
  · cases hx

/-! ## Runs: every program state of a run is reachable by its own program -/

section Reach
variable {P : Type}

/-- The program states agent `a` reaches from its start: under any memory for a segment, and
with the values of a group that fires. -/
inductive PCReach (l : Launch P) (a : Agent) : VeriTile.Dist.Cursor P → Prop
  | start {pc : P} : l.start a = some pc → PCReach l a (.ready pc)
  | next {pc : P} {σ : DistState} {c : VeriTile.Dist.Cursor P} : PCReach l a (.ready pc) →
      ((l.program a).next pc σ).cursor = some c → PCReach l a c
  | fire {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → P} {s : Machine}
      {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)} : PCReach l a (.waiting h t k) →
      FireGroup l a s (h :: t) final vs → PCReach l a (.ready (k vs))

/-- A group appends one issued occurrence per member. -/
theorem fireGroup_history {l : Launch P} {a : Agent} {s final : Machine} {es : List Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l a s es final vs) :
    final.history = s.history ++ es.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih]

/-- The occurrences a run's own programs leave: a segment of a reachable ready state, or a member
of a reachable group. -/
def OccReach (l : Launch P) : Occurrence → Prop
  | .segment a rd wr => ∃ pc m m', PCReach l a (.ready pc) ∧
      ((l.program a).segment pc).run m = some m' ∧
      rd = ((l.program a).segment pc).reads m ∧ wr = ((l.program a).segment pc).writes m
  | .issued a x => ∃ h t k, PCReach l a (.waiting h t k) ∧ x ∈ h :: t
  | .delivered .. => True

/-- The invariant of a run: program states are reachable and occurrences come from them. -/
def RunReach (l : Launch P) (s : Config P) : Prop :=
  (∀ a c, s.pc a = some c → PCReach l a c) ∧ ∀ o ∈ s.history, OccReach l o

theorem runReach_initial (l : Launch P) (σ : DistState) : RunReach l (l.initial σ) := by
  refine ⟨fun a c h => ?_, fun o ho => by simp [Launch.initial] at ho⟩
  simp only [Launch.initial, Option.map_eq_some_iff] at h
  obtain ⟨pc, hpc, rfl⟩ := h
  exact .start hpc

theorem runReach_step {l : Launch P} {s t : Config P} {c : Choice} (hs : RunReach l s)
    (st : step l s c t) : RunReach l t := by
  cases st with
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    refine ⟨fun b c' hb => ?_, fun o ho => ?_⟩
    · by_cases hab : b = a
      · subst hab
        simp only [Function.update_self] at hb
        exact .next (hs.1 _ _ atPC) hb
      · simp only [Function.update_of_ne hab] at hb
        exact hs.1 _ _ hb
    · simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact hs.2 _ ho
      · subst code
        exact ⟨pc, s.mem, mem, hs.1 _ _ atPC, success, rfl, rfl⟩
  | fire atPC owned events =>
    rename_i a h t' k final values
    have hh := fireGroup_history events
    refine ⟨fun b c' hb => ?_, fun o ho => ?_⟩
    · by_cases hab : b = a
      · subst hab
        simp only [Function.update_self, Option.some.injEq] at hb
        subst hb
        exact .fire (hs.1 _ _ atPC) events
      · simp only [Function.update_of_ne hab] at hb
        exact hs.1 _ _ hb
    · simp only [hh, List.mem_append, List.mem_map] at ho
      rcases ho with ho | ⟨x, hx, rfl⟩
      · exact hs.2 _ ho
      · exact ⟨h, t', k, hs.1 _ _ atPC, hx⟩
  | deliver outstanding bound counter ordered disjointSignal access free =>
    refine ⟨hs.1, fun o ho => ?_⟩
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact hs.2 _ ho
    · exact True.intro

/-- **Run reachability.** Every program state and every occurrence of a run from the start comes
from the agents' own reachable program states. -/
theorem run_reach {l : Launch P} {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f) : RunReach l f := by
  suffices ∀ s, RunReach l s → ∀ {sched f}, Run l s sched f → RunReach l f from
    this _ (runReach_initial l σ) run
  intro s hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (runReach_step hs st)

end Reach

/-! ## The program states of a generated thread -/

section Stages
variable (v C N r tx : Nat)

/-- The events of thread `tx` of rank `r`, in program order. -/
def eArr : Emission := ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩
def eWait1 : Emission := ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (128 * N) .plain, .noValue⟩
def eRel : Emission :=
  ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .atomic .sys .release⟩, .noValue⟩
def tRel : List Emission := (if tx < N then [tx] else []).map fun d =>
  ⟨genAgent r tx, BlocksCut.wordRelease (barrierView N r).base 1 r d, .noValue⟩
def eWait2 : Emission :=
  ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain, .noValue⟩
/-- The DL-140 word release of `DD:208`, a group of its own under #2804 F21. -/
def xRel : Emission := ⟨genAgent r tx, BlocksCut.wordRelease (barrierView N r).base 1 r tx, .noValue⟩
def eLd : Emission :=
  ⟨genAgent r tx, .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ (.atomic .sys .acquire), .noValue⟩
def eSync (m : Nat) : Emission := ⟨genAgent r tx, SyncCut.half ⟨r, [0]⟩ 128 m, .noValue⟩

/-- The program, and the continuation-shaped stages of `genK24P_thread_run_fill`. -/
noncomputable abbrev prog := progP (plan128 v) C N r tx

end Stages

/-! ## Segment footprints -/

/-- An effect reads and writes only cells in `X`, from frames in `P`. -/
def FootIn (F : Fx) (P : Expr.Frame → Prop) (X : Addr → Prop) : Prop :=
  ∀ f, P f → (∀ p ∈ F.reads f, X p) ∧ ∀ p ∈ F.writes f, X p

/-- An effect keeps `P`. -/
def Keeps (F : Fx) (P : Expr.Frame → Prop) : Prop := ∀ f g, P f → F.run f = .ok g → P g

theorem footIn_ok {P : Expr.Frame → Prop} {X : Addr → Prop} : FootIn Fx.ok P X :=
  fun _ _ => ⟨fun _ h => h.elim, fun _ h => h.elim⟩

theorem footIn_seq {A B : Fx} {P : Expr.Frame → Prop} {X : Addr → Prop} (ha : FootIn A P X)
    (hk : Keeps A P) (hb : FootIn B P X) : FootIn (Fx.seq A B) P X := by
  intro f hf
  obtain ⟨r1, w1⟩ := ha f hf
  refine ⟨fun p hp => ?_, fun p hp => ?_⟩ <;> simp only [Fx.seq, Set.mem_union] at hp <;>
    rcases hp with hp | hp
  · exact r1 p hp
  · split at hp
    · exact (hb _ (hk _ _ hf ‹_›)).1 p hp
    · exact hp.elim
  · exact w1 p hp
  · split at hp
    · exact (hb _ (hk _ _ hf ‹_›)).2 p hp
    · exact hp.elim

theorem footIn_seq_any {A B : Fx} {P : Expr.Frame → Prop} {X : Addr → Prop} (ha : FootIn A P X)
    (hb : FootIn B (fun _ => True) X) : FootIn (Fx.seq A B) P X := by
  intro f hf
  obtain ⟨r1, w1⟩ := ha f hf
  refine ⟨fun p hp => ?_, fun p hp => ?_⟩ <;> simp only [Fx.seq, Set.mem_union] at hp <;>
    rcases hp with hp | hp
  · exact r1 p hp
  · split at hp
    · exact (hb _ trivial).1 p hp
    · exact hp.elim
  · exact w1 p hp
  · split at hp
    · exact (hb _ trivial).2 p hp
    · exact hp.elim

theorem footIn_cond {α : Type} {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr}
    {k : α → Fx} {P : Expr.Frame → Prop} {X : Addr → Prop} (hG : ∀ f, P f → ∀ p ∈ G f, X p)
    (hk : ∀ x, FootIn (k x) P X) : FootIn (Fx.cond g G k) P X := by
  intro f hf
  refine ⟨fun p hp => ?_, fun p hp => ?_⟩ <;> simp only [Fx.cond, Set.mem_union] at hp
  · rcases hp with hp | hp
    · exact hG f hf p hp
    · split at hp
      · exact (hk _ f hf).1 p hp
      · exact hp.elim
  · split at hp
    · exact (hk _ f hf).2 p hp
    · exact hp.elim

/-- The cells thread `tx` of rank `r` may touch in a segment: its share of the four control
tensors (the clears) and its own thread-local cells (`barrier_acq[0]`, a pending result). -/
def OwnCell (v C N r tx : Nat) (p : Addr) : Prop :=
  ClearedBy v C N r tx p ∨ p.space = .local ⟨r, [0]⟩ tx

/-- The segment of the generated thread at cursor `q` reads and writes only its own cells. -/
def SegFoot (v C N r tx : Nat) (q : Cursor) : Prop := ∀ σ,
  (∀ p ∈ ((prog v C N r tx).segment (.ok q)).reads σ, OwnCell v C N r tx p) ∧
  ∀ p ∈ ((prog v C N r tx).segment (.ok q)).writes σ, OwnCell v C N r tx p

/-- UNSIGNED (round 13). A thread-local cell of thread `tx` of rank `r`. -/
def LocCell (r tx : Nat) (p : Addr) : Prop := p.space = .local ⟨r, [0]⟩ tx

/-- UNSIGNED (round 13). The segment at `q` writes only the thread's local cells. -/
def SegLoc (v C N r tx : Nat) (q : Cursor) : Prop :=
  ∀ σ, ∀ p ∈ ((prog v C N r tx).segment (.ok q)).writes σ, LocCell r tx p

/-- UNSIGNED (round 13). Every run of the segment at `q` leaves the thread's share of the four
control tensors at `zeroCell` (the clearing segment, `DD:203`–`DD:206`). -/
def SegZero (v C N r tx : Nat) (q : Cursor) : Prop :=
  ∀ σ σ', ((prog v C N r tx).segment (.ok q)).run σ = some σ' →
    ∀ p, ClearedBy v C N r tx p → σ'.cell p = zeroCell C N r "channel_start_offset"

/-- `SegFoot`, and (round 12) the segment at `q` has sound footprints: the `footprints` field of
`SoundLaunch` at `q`; and (round 13) the write-set split: the segment either writes only
thread-local cells or is the clearing segment. -/
def SegOwn (v C N r tx : Nat) (q : Cursor) : Prop :=
  SegFoot v C N r tx q ∧ ((prog v C N r tx).segment (.ok q)).FootprintSound ∧
    (SegLoc v C N r tx q ∨ SegZero v C N r tx q)

theorem footIn_mono {F : Fx} {P : Expr.Frame → Prop} {X Y : Addr → Prop} (h : FootIn F P X)
    (hXY : ∀ p, X p → Y p) : FootIn F P Y :=
  fun f hf => ⟨fun p hp => hXY p ((h f hf).1 p hp), fun p hp => hXY p ((h f hf).2 p hp)⟩

/-- UNSIGNED (round 13). The write-back touches only the thread's local cells. -/
theorem wb_loc (C N r tx : Nat) (pend : Option LocalWord) {P : Expr.Frame → Prop} :
    FootIn (LocalWord.writeback (genArgsP C N r tx).worker pend) P (LocCell r tx) := by
  intro f _
  cases pend with
  | none => exact footIn_ok (P := fun _ => True) f trivial
  | some x =>
    simp only [LocalWord.writeback, genArgsP, genArgs, ScaleArgs.worker]
    split_ifs with h
    · refine ⟨fun p hp => hp.elim, fun p hp => ?_⟩
      change p ∈ ({x.dst} : Set Addr) at hp
      rw [Set.mem_singleton_iff] at hp
      subst hp
      exact (by simpa [ScaleArgs.execContext, ScaleArgs.linearThreadIdx] using h)
    · exact footIn_ok (P := fun _ => True) f trivial

theorem wb_foot (v C N r tx : Nat) (pend : Option LocalWord) {P : Expr.Frame → Prop} :
    FootIn (LocalWord.writeback (genArgsP C N r tx).worker pend) P (OwnCell v C N r tx) :=
  footIn_mono (wb_loc C N r tx pend) fun _ h => .inr h

/-- The flat walk's footprint is its checked effect's. -/
theorem segIn_flat {v C N r tx : Nat} {q : Cursor} {X : Addr → Prop}
    (hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.false)
    {P : Expr.Frame → Prop} (hP : ∀ σ, P {q.frame (.single default) with memory := σ})
    (h : FootIn (q.effect (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx)) P X) (σ : DistState) :
    (∀ p ∈ ((prog v C N r tx).segment (.ok q)).reads σ, X p) ∧
      ∀ p ∈ ((prog v C N r tx).segment (.ok q)).writes σ, X p := by
  have hw : Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
      (genLibP (plan128 v) C N r tx) = Nested.flat (genArgsP C N r tx).worker
      (genArgsP C N r tx).signalRegion q (genLibP (plan128 v) C N r tx) := by
    simp [Nested.walk, hn]
  have hc := footIn_seq_any h (footIn_cond (g := q.cutAfter (genArgsP C N r tx).worker
    (genArgsP C N r tx).signalRegion) (G := fun _ => ∅) (k := fun _ => Fx.ok)
    (fun _ _ _ h => h.elim) fun _ => footIn_ok)
  simp only [prog, progP, Nested.program, hw, Nested.flat, Walk.fx, Fx.segment,
    Cursor.checkedEffect]
  exact hc _ (hP σ)

theorem segOwn_flat {v C N r tx : Nat} {q : Cursor}
    (hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.false)
    {P : Expr.Frame → Prop} (hP : ∀ σ, P {q.frame (.single default) with memory := σ})
    (h : FootIn (q.effect (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx)) P
      (OwnCell v C N r tx)) : SegFoot v C N r tx q :=
  segIn_flat hn hP h

/-- UNSIGNED (round 13). A flat segment whose effect writes only local cells. -/
theorem segLoc_flat {v C N r tx : Nat} {q : Cursor}
    (hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.false)
    {P : Expr.Frame → Prop} (hP : ∀ σ, P {q.frame (.single default) with memory := σ})
    (h : FootIn (q.effect (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx)) P
      (LocCell r tx)) : SegLoc v C N r tx q :=
  fun σ => (segIn_flat hn hP h σ).2

theorem effect_loc {v C N r tx : Nat} {q : Cursor} (hc : q.code = []) {P : Expr.Frame → Prop} :
    FootIn (q.effect (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx)) P (LocCell r tx) := by
  have hl : q.localPrefix = .ok [] := by simp [Cursor.localPrefix, hc, Macro.anyNestedList]
  simp only [Cursor.effect, hl, stmtsFx]
  exact footIn_seq_any (wb_loc C N r tx q.pending) footIn_ok

theorem effect_nil {v C N r tx : Nat} {q : Cursor} (hc : q.code = []) {P : Expr.Frame → Prop} :
    FootIn (q.effect (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx)) P
      (OwnCell v C N r tx) :=
  footIn_mono (effect_loc hc) fun _ h => .inr h

/-- UNSIGNED (round 12). A segment of a generated thread at a cursor with scoped names has sound footprints. -/
theorem segFS_scoped (v C N r tx : Nat) {q : Cursor} (hs : Expr.Scoped (genAgent r tx) q.names) :
    ((prog v C N r tx).segment (.ok q)).FootprintSound :=
  Nested.program_sound_lib (contractsSoundAt_threadLibraryAt (genArgsP C N r tx).worker (plan128 v))
    (thread_allocsScoped _ _ _) _ (.ok q) fun p hp => by
      cases hp; rw [genWorkerP_agent]; exact hs

/-- UNSIGNED (round 12). A cursor with no statement before its site whose local prefix runs as the identity has a
segment with sound footprints, with no scoping premise. -/
theorem segFS_nil (v C N r tx : Nat) {q : Cursor} (hc : q.code = [])
    (ha : ∀ σ, q.after (genArgsP C N r tx).worker σ = .ok (q.frame σ)) :
    ((prog v C N r tx).segment (.ok q)).FootprintSound := by
  have W := (Nested.walk_sound_lib
    (contractsSoundAt_threadLibraryAt (genArgsP C N r tx).worker (plan128 v))
    (thread_allocsScoped _ _ _) (genArgsP C N r tx).signalRegion q).fx
  have hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.false := by rw [hc]; rfl
  have hw : Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
      (genLibP (plan128 v) C N r tx) = Nested.flat (genArgsP C N r tx).worker
      (genArgsP C N r tx).signalRegion q (genLibP (plan128 v) C N r tx) := by
    simp [Nested.walk, hn]
  have hid : ∀ σ g, (Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
      (genLibP (plan128 v) C N r tx)).fx.run (q.frame σ) = .ok g → g.memory = σ := by
    intro σ g hg
    rw [hw] at hg
    simp only [Nested.flat, Walk.fx, Cursor.checkedEffect, Fx.seq, Fx.cond, Fx.ok] at hg
    have h1 : (q.effect (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx)).run
        (q.frame σ) = .ok (q.frame σ) := by
      have := ha σ; rw [← after_lib_of_code_nil hc σ (genLibP (plan128 v) C N r tx)] at this
      exact this
    rw [h1] at hg
    simp only [bind, Except.bind] at hg
    split at hg
    · cases hg
    · cases hg; rfl
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' h p hp
    simp only [prog, progP, Nested.program, Fx.segment] at h hp
    cases hr : (Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
        (genLibP (plan128 v) C N r tx)).fx.run {q.frame (.single default) with memory := σ} with
    | error e => simp [hr, Except.toOption] at h
    | ok g =>
      simp only [hr, Except.toOption, Option.map_some, Option.some.injEq] at h
      subst h
      exact W.frame _ g hr p hp
  · intro σ σ' h
    simp only [prog, progP, Nested.program, Fx.segment] at h ⊢
    cases hr : (Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
        (genLibP (plan128 v) C N r tx)).fx.run {q.frame (.single default) with memory := σ} with
    | error e => simp [hr, Except.toOption] at h
    | ok g =>
      simp only [hr, Except.toOption, Option.map_some, Option.some.injEq] at h
      have := hid σ g hr
      subst h; rw [this]
      exact ⟨⟨_, (σ.setView_view _).symm⟩, fun _ _ _ => rfl⟩
  · intro σ₁ σ₂ hag hsl
    have hd := W.determine {q.frame (.single default) with memory := σ₁} σ₂ hag
      (by simpa [genWorkerP_agent] using hsl)
    simp only [prog, progP, Nested.program, Fx.segment] at hd ⊢
    obtain ⟨hr, hw', hd⟩ := hd
    refine ⟨hr, hw', fun σ₁' h => ?_⟩
    cases hr1 : (Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
        (genLibP (plan128 v) C N r tx)).fx.run {q.frame (.single default) with memory := σ₁} with
    | error e => simp [hr1, Except.toOption] at h
    | ok g =>
      simp only [hr1, Except.toOption, Option.map_some, Option.some.injEq] at h
      subst h
      obtain ⟨τ, hτ, hagw, hslw⟩ := hd g hr1
      refine ⟨τ, ?_, hagw, by simpa [genWorkerP_agent] using hslw⟩
      simp only [genLibP] at hτ ⊢
      simp [hτ, Except.toOption]

/-- A cursor with no statement before its site, whose local prefix runs as the identity, has a
segment on its own cells only, with sound footprints. -/
theorem segOwn_nil {v C N r tx : Nat} {q : Cursor} (hc : q.code = [])
    (ha : ∀ σ, q.after (genArgsP C N r tx).worker σ = .ok (q.frame σ)) : SegOwn v C N r tx q :=
  ⟨segOwn_flat (P := fun _ => True) (by rw [hc]; rfl) (fun _ => trivial) (effect_nil hc),
    segFS_nil v C N r tx hc ha,
    .inl (segLoc_flat (P := fun _ => True) (by rw [hc]; rfl) (fun _ => trivial) (effect_loc hc))⟩

/-- UNSIGNED (round 12). A cursor with no statement left and no pending write-back. -/
theorem segOwn_fin {v C N r tx : Nat} {q : Cursor} (ht : q.todo = []) (hp : q.pending = none) :
    SegOwn v C N r tx q := by
  have hc : q.code = [] := by simp [Cursor.code, ht]
  refine segOwn_nil hc fun σ => ?_
  have hl : q.localPrefix = .ok [] := by simp [Cursor.localPrefix, hc, Macro.anyNestedList]
  simp [Cursor.after, Cursor.effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind,
    Except.bind]


theorem footIn_assignVar (ctx : Worker) (lib : Ops.Library) (n : Name) (k : Nat)
    {P : Expr.Frame → Prop} {X : Addr → Prop} :
    FootIn (stmtFx ctx (.assign (.variable n) (.integer k)) lib) P X := by
  intro f _
  simp [stmtFx, stepFx, Expr.stepReads, Expr.stepWrites, Expr.evalReads]

/-- The start segment (the launch facts and patched 209) touches no cell. -/
theorem segOwn_start (v C N r tx : Nat) (σ₀ : DistState) :
    SegOwn v C N r tx (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) []) := by
  have hl : (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) []).localPrefix = .ok
      [numRanksFact N, SyncCut.declareThreads 128,
        .assign (.variable (BlocksCut.keyName `barrier_signal)) (.integer 0),
        .assign (.variable (BlocksCut.countName `barrier_signal)) (.integer (128 * N)), tidL tx] := rfl
  have hF : FootIn ((Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) []).effect
      (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx)) (fun _ => True) (LocCell r tx) := by
    simp only [Cursor.effect, hl, stmtsFx]
    exact footIn_seq_any (wb_loc C N r tx _) <|
      footIn_seq_any (footIn_assignVar _ _ _ _) <| footIn_seq_any (footIn_assignVar _ _ _ _) <|
      footIn_seq_any (footIn_assignVar _ _ _ _) <| footIn_seq_any (footIn_assignVar _ _ _ _) <|
      footIn_seq_any (footIn_assignVar _ _ _ _) footIn_ok
  exact ⟨segOwn_flat (P := fun _ => True) rfl (fun _ => trivial) (footIn_mono hF fun _ h => .inr h),
    segFS_scoped v C N r tx (scoped_frame0 C N r tx σ₀),
    .inl (segLoc_flat (P := fun _ => True) rfl (fun _ => trivial) hF)⟩

/-- One clear: it reads nothing, writes the thread's share and keeps the bindings. -/
theorem clear_foot (v C N r tx : Nat) {region : String} (hreg : region ∈ ctrlRegions) :
    FootIn (stmtFx (genArgsP C N r tx).worker (clearCall (Name.mkSimple region))
        (genLibP (plan128 v) C N r tx)) (fun f => CtrlBound C N r f.names) (OwnCell v C N r tx) ∧
    Keeps (stmtFx (genArgsP C N r tx).worker (clearCall (Name.mkSimple region))
        (genLibP (plan128 v) C N r tx)) (fun f => CtrlBound C N r f.names) := by
  have hs : stmtFx (genArgsP C N r tx).worker (clearCall (Name.mkSimple region))
      (genLibP (plan128 v) C N r tx) = invokeFx (genArgsP C N r tx).worker
      (clearCall (Name.mkSimple region)) (genLibP (plan128 v) C N r tx) := rfl
  rw [hs]
  refine ⟨fun f hf => ?_, fun f g hf hg => ?_⟩
  · have hk := clear_contract_lookup v C N r tx hreg f (hf _ hreg)
    simp only [invokeFx, clearCall] at hk ⊢
    rw [hk]
    refine ⟨fun p hp => ?_, fun p hp => ?_⟩
    · simp [Ops.threadClearContract, Ops.threadFillContract, Ops.writeContract] at hp
    · simp only [Ops.threadClearContract, Ops.threadFillContract, Ops.writeContract,
        Set.mem_setOf_eq] at hp
      exact .inl ⟨region, hreg, by simpa [Ops.agentThread?, genAgent] using hp⟩
  · have hk := clear_contract_lookup v C N r tx hreg f (hf _ hreg)
    simp only [invokeFx, clearCall] at hk hg
    simp only [hk, applyContract, bind, Except.bind] at hg
    split at hg
    · cases hg; exact hf
    · cases hg

/-- UNSIGNED (round 13). A run of a flat segment ends in the memory of the cursor's `after`. -/
theorem seg_run_after {v C N r tx : Nat} {q : Cursor}
    (hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.false) {σ σ' : DistState}
    {f : Expr.Frame}
    (ha : q.after (genArgsP C N r tx).worker σ (genLibP (plan128 v) C N r tx) = .ok f)
    (h : ((prog v C N r tx).segment (.ok q)).run σ = some σ') : σ' = f.memory := by
  have hw : Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
      (genLibP (plan128 v) C N r tx) = Nested.flat (genArgsP C N r tx).worker
      (genArgsP C N r tx).signalRegion q (genLibP (plan128 v) C N r tx) := by
    simp [Nested.walk, hn]
  simp only [prog, progP, Nested.program, Fx.segment] at h
  cases hr : (Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
      (genLibP (plan128 v) C N r tx)).fx.run {q.frame (.single default) with memory := σ} with
  | error e => simp [hr, Except.toOption] at h
  | ok g =>
    simp only [hr, Except.toOption, Option.map_some, Option.some.injEq] at h
    subst h
    rw [hw] at hr
    simp only [Nested.flat, Walk.fx, Cursor.checkedEffect, Fx.seq, Fx.cond, Fx.ok] at hr
    have h1 : (q.effect (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx)).run
        {q.frame (.single default) with memory := σ} = .ok f := ha
    rw [h1] at hr
    simp only [bind, Except.bind] at hr
    split at hr
    · cases hr
    · cases hr; rfl

/-- UNSIGNED (round 13). **The clearing segment zeroes the share**: every run of the segment at
the `DD:208` cursor (the four clears, `DD:203`–`DD:206`) leaves every cell of the thread's share
at `zeroCell`. -/
theorem segZero_clears (v C N r tx : Nat) (htx : tx < 128) {q : Cursor} (ht : q.todo = k24PTail)
    (hsig : q.signals = []) (hpend : q.pending = none) (hb : CtrlBound C N r q.names) :
    SegZero v C N r tx q := by
  intro σ σ' h p hp
  obtain ⟨f, hf, -, hc⟩ := genK24P_clears_after v C N r tx htx ht hsig hpend hb σ
  rw [seg_run_after (by simp only [Cursor.code, ht, hsig]; rfl) hf h]
  exact (hc p).1 hp

/-- The `DD:208` cursor: the four clears touch only the thread's share. -/
theorem segOwn_clears (v C N r tx : Nat) (htx : tx < 128) {q : Cursor} (ht : q.todo = k24PTail)
    (hsig : q.signals = []) (hpend : q.pending = none) (hb : CtrlBound C N r q.names)
    (hs : Expr.Scoped (genAgent r tx) q.names) : SegOwn v C N r tx q := by
  refine ⟨?_, segFS_scoped v C N r tx hs, .inr (segZero_clears v C N r tx htx ht hsig hpend hb)⟩
  have hl : q.localPrefix = .ok k24Clears := by
    simp only [Cursor.localPrefix, Cursor.code, ht, hsig]; rfl
  refine segOwn_flat (P := fun f => CtrlBound C N r f.names)
    (by simp only [Cursor.code, ht, hsig]; rfl) (fun _ => hb) ?_
  simp only [Cursor.effect, hl, hpend, k24Clears, stmtsFx]
  have c1 := clear_foot v C N r tx (region := "channel_start_offset") (by simp [ctrlRegions])
  have c2 := clear_foot v C N r tx (region := "channel_end_offset") (by simp [ctrlRegions])
  have c3 := clear_foot v C N r tx (region := "channel_head_idx") (by simp [ctrlRegions])
  have c4 := clear_foot v C N r tx (region := "channel_tail_idx") (by simp [ctrlRegions])
  exact footIn_seq (wb_foot v C N r tx none) (fun f g hf hg => by
      simp only [LocalWord.writeback, Fx.ok, Except.ok.injEq] at hg; exact hg ▸ hf) <|
    footIn_seq c1.1 c1.2 <| footIn_seq c2.1 c2.2 <| footIn_seq c3.1 c3.2 <|
    footIn_seq c4.1 c4.2 footIn_ok


theorem footIn_leaf (chk : Expr.Frame → Except String Unit) (rs : List Statement)
    {P : Expr.Frame → Prop} {X : Addr → Prop} : FootIn (Walk.leaf chk rs).fx P X :=
  footIn_cond (fun _ _ _ h => h.elim) fun _ => footIn_ok

/-- The `DD:208` return cursor: patched 218 allocates, patched 219 reads only bindings. -/
theorem segOwn_tail (v C N r tx : Nat) {q : Cursor} (ht : q.todo = [acq, if219, sync221])
    (hsig : q.signals = []) (hpend : q.pending = none) (hs : Expr.Scoped (genAgent r tx) q.names) :
    SegOwn v C N r tx q := by
  have hn := tail_code q ht hsig
  have hw : ∀ X : Addr → Prop, FootIn (Walk.seq (LocalWord.writeback (genArgsP C N r tx).worker q.pending)
      (Nested.walkL (genArgsP C N r tx).worker q.signals
        (Nested.check (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q) q.todo []
        (.leaf (Nested.check (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q [])
          []) (genLibP (plan128 v) C N r tx))).fx (fun _ => True) X := by
    intro X
    rw [ht, hsig, hpend, tail_walk]
    refine footIn_seq_any (A := Fx.ok) footIn_ok (footIn_seq_any ?_ (footIn_cond ?_ fun x => ?_))
    · intro f _
      simp [stmtFx, acq, genArgsP, k24PAllocs, allocFx, ScaleArgs.worker, ScaleArgs.execContext]
    · intro f _ p hp
      simp [Expr.evalReads] at hp
    · beta_reduce
      split
      · exact footIn_leaf _ _
      · exact footIn_leaf _ _
      · exact fun _ _ => ⟨fun _ h => h.elim, fun _ h => h.elim⟩
  refine ⟨fun σ => ?_, segFS_scoped v C N r tx hs, .inl fun σ => ?_⟩
  · simp only [prog, progP, Nested.program, Nested.walk, hn, if_true, Fx.segment]
    exact hw _ _ trivial
  · simp only [prog, progP, Nested.program, Nested.walk, hn, if_true, Fx.segment]
    exact (hw (LocCell r tx) _ trivial).2

theorem evalReads_literal (f : Expr.Frame) (i : Int) : Expr.evalReads f (MemCut.literal i) = ∅ := by
  unfold MemCut.literal; split <;> simp [Expr.evalReads]

theorem loadValue_literal {cell : VeriTile.Triton.MemCell} {w : Value}
    (h : MemCut.loadValue cell = .ok w) : ∃ i, w = MemCut.literal i := by
  unfold MemCut.loadValue at h
  split at h
  · split at h
    · cases h; exact ⟨_, rfl⟩
    · cases h
  · split at h
    · cases h; exact ⟨_, rfl⟩
    · cases h
  · cases h

open private lookupView from VeriTile.TileLang.DSL.Expr in
theorem segOwn_wb_of (v C N r tx : Nat) (g : Expr.Frame) {w : Value}
    (hn : Macro.anyNestedList (Cursor.site []) [.assign (.index `barrier_acq [.atIndex (.integer 0)]) w] = Bool.false)
    (hl : (ldNext (Cursor.start (withAcq g r tx) [sync221] []) w).localPrefix =
      .ok [.assign (.index `barrier_acq [.atIndex (.integer 0)]) w])
    (hc : (ldNext (Cursor.start (withAcq g r tx) [sync221] []) w).code =
      [.assign (.index `barrier_acq [.atIndex (.integer 0)]) w])
    (hr : ∀ f, Expr.evalReads f w = ∅) (hs : Expr.Scoped (genAgent r tx) g.names) :
    SegOwn v C N r tx (ldNext (Cursor.start (withAcq g r tx) [sync221] []) w) := by
  have hF : FootIn ((ldNext (Cursor.start (withAcq g r tx) [sync221] []) w).effect
      (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx))
      (fun f => f.names.lookup `barrier_acq = some (.region (acqView r tx))) (LocCell r tx) := by
    simp only [Cursor.effect, hl, stmtsFx]
    refine footIn_seq (wb_loc C N r tx _) (fun f g hf hg => ?_) (footIn_seq_any ?_ footIn_ok)
    · simp only [ldNext, Cursor.start, LocalWord.writeback, Fx.ok, Except.ok.injEq] at hg
      exact hg ▸ hf
    · intro f hf
      refine ⟨fun p hp => ?_, fun p hp => ?_⟩
      · simp [stmtFx, stepFx, Expr.stepReads, hr, Expr.indexReads, Expr.evalReads] at hp
      · simp only [stmtFx, stepFx, Expr.stepWrites, Expr.indexCell] at hp
        simp [lookupView, hf, Expr.subscripts, Expr.eval, Expr.Region.select, acqView, bind,
          Except.bind, pure, Except.pure] at hp
        split at hp
        · rename_i d heq
          rw [Set.mem_singleton_iff] at hp
          subst hp
          show LocCell r tx _
          repeat' split at heq
          all_goals first | (cases heq; rfl) | cases heq
        · exact hp.elim
  have hP : ∀ σ, (fun f : Expr.Frame => f.names.lookup `barrier_acq = some (.region (acqView r tx)))
      {(ldNext (Cursor.start (withAcq g r tx) [sync221] []) w).frame (.single default) with memory := σ} :=
    fun _ => by simp [ldNext, Cursor.start, Cursor.frame, withAcq]
  exact ⟨segOwn_flat (by rw [hc]; exact hn) hP (footIn_mono hF fun _ h => .inr h),
    segFS_scoped v C N r tx (scoped_acq hs), .inl (segLoc_flat (by rw [hc]; exact hn) hP hF)⟩

theorem segOwn_wb (v C N r tx : Nat) (g : Expr.Frame) {cell : VeriTile.Triton.MemCell}
    {w : Value} (hw : MemCut.loadValue cell = .ok w) (hs : Expr.Scoped (genAgent r tx) g.names) :
    SegOwn v C N r tx (ldNext (Cursor.start (withAcq g r tx) [sync221] []) w) := by
  obtain ⟨i, rfl⟩ := loadValue_literal hw
  unfold MemCut.literal
  split
  · exact segOwn_wb_of v C N r tx g rfl rfl rfl (fun _ => rfl) hs
  · exact segOwn_wb_of v C N r tx g rfl rfl rfl (fun _ => by simp [Expr.evalReads]) hs


section Stages2
variable (v C N r tx : Nat)

/-- The last stage: no statement, no pending write-back, no terminal actions, and the finish. -/
def FinS (q : Cursor) : Prop := q.todo = [] ∧ q.pending = none ∧ q.terminal = none ∧
  ∀ σ, (prog v C N r tx).next (.ok q) σ = .finish
def SR2 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ ws, ∃ p, k ws = .ok p ∧ FinS v C N r tx p
def SR1 (q : Cursor) : Prop := ∀ σ, ∃ k, (prog v C N r tx).next (.ok q) σ =
  .emitGroup (eSync r tx (2 * 0 + 1)) [] k ∧ SR2 v C N r tx k
def SF (q : Cursor) : Prop := ∀ σ, SyncFinish (plan128 v) C N r tx 0 q σ
def LdK (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  (∀ cell w, MemCut.loadValue cell = .ok w → ∃ q, k [some cell] = .ok q ∧ SegOwn v C N r tx q ∧
    SF v C N r tx q) ∧
  ∀ cell e, MemCut.loadValue cell = .error e → k [some cell] = .error e
def Q4 (q : Cursor) : Prop := ∀ σ,
  (tx < N → ∃ k, (prog v C N r tx).next (.ok q) σ = .emitGroup (eLd r tx) [] k ∧ LdK v C N r tx k) ∧
  (N ≤ tx → SyncFinish (plan128 v) C N r tx 0 q σ)
def K3 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ ws, ∃ p, k ws = .ok p ∧ SegOwn v C N r tx p ∧ Q4 v C N r tx p
def Q3 (q : Cursor) : Prop := ∀ σ, ∃ k, (prog v C N r tx).next (.ok q) σ =
  .emitGroup (eWait2 N r tx) [] k ∧ K3 v C N r tx k
def K2' (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ vs, ∃ p, k vs = .ok p ∧ SegOwn v C N r tx p ∧ Q3 v C N r tx p
/-- #2804 F21: the cursor after the word release, whose next group is the arrival alone. -/
def QA (q : Cursor) : Prop := ∀ σ, ∃ k, (prog v C N r tx).next (.ok q) σ =
  .emitGroup (eRel r tx) [] k ∧ K2' v C N r tx k
def KW (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ vs, ∃ p, k vs = .ok p ∧ SegOwn v C N r tx p ∧ QA v C N r tx p
def Q2 (q : Cursor) : Prop := (∀ σ, Dd208Tail (plan128 v) C N r tx 0 q σ) ∧ SegZero v C N r tx q
def K2 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ ws, ∃ p, k ws = .ok p ∧ SegOwn v C N r tx p ∧ Q2 v C N r tx p
def Q1 (q : Cursor) : Prop := ∀ σ, ∃ k, (prog v C N r tx).next (.ok q) σ =
  .emitGroup (eWait1 N r tx) [] k ∧ K2 v C N r tx k
def K1 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ vs, ∃ p, k vs = .ok p ∧ SegOwn v C N r tx p ∧ Q1 v C N r tx p

/-- **The stages of a generated thread** (`genK24P_thread_run_fill`, with the error state of a
load whose cell is not an int32). -/
inductive Stage (σ₀ : DistState) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | start : Stage σ₀ (.ready (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])))
  | arr {k} : K1 v C N r tx k → Stage σ₀ (.waiting (eArr r tx) [] k)
  | q1 {q} : SegOwn v C N r tx q → Q1 v C N r tx q → Stage σ₀ (.ready (.ok q))
  | wait1 {k} : K2 v C N r tx k → Stage σ₀ (.waiting (eWait1 N r tx) [] k)
  | q2 {q} : SegOwn v C N r tx q → Q2 v C N r tx q → Stage σ₀ (.ready (.ok q))
  | wrel {k} : tx < N → KW v C N r tx k → Stage σ₀ (.waiting (xRel N r tx) [] k)
  | qa {q} : SegOwn v C N r tx q → QA v C N r tx q → Stage σ₀ (.ready (.ok q))
  | rel {k} : K2' v C N r tx k → Stage σ₀ (.waiting (eRel r tx) [] k)
  | q3 {q} : SegOwn v C N r tx q → Q3 v C N r tx q → Stage σ₀ (.ready (.ok q))
  | wait2 {k} : K3 v C N r tx k → Stage σ₀ (.waiting (eWait2 N r tx) [] k)
  | q4 {q} : SegOwn v C N r tx q → Q4 v C N r tx q → Stage σ₀ (.ready (.ok q))
  | ld {k} : tx < N → LdK v C N r tx k → Stage σ₀ (.waiting (eLd r tx) [] k)
  | sf {q} : SegOwn v C N r tx q → SF v C N r tx q → Stage σ₀ (.ready (.ok q))
  | sync0 {k} : SyncRest (plan128 v) C N r tx 0 k → Stage σ₀ (.waiting (eSync r tx (2 * 0)) [] k)
  | sr1 {q} : SegOwn v C N r tx q → SR1 v C N r tx q → Stage σ₀ (.ready (.ok q))
  | sync1 {k} : SR2 v C N r tx k → Stage σ₀ (.waiting (eSync r tx (2 * 0 + 1)) [] k)
  | fin {q} : SegOwn v C N r tx q → FinS v C N r tx q → Stage σ₀ (.ready (.ok q))
  | err {e} : Stage σ₀ (.ready (.error e))

end Stages2

/-- A load group fires with the loaded cell. -/
theorem fireGroup_load {P : Type} {l : Launch P} {a : Agent} {s final : Machine} {x : Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} {p : Addr} {m : VeriTile.Dist.Mode}
    (hx : x.event = .access .load p m) (hd : x.data = .noValue)
    (g : FireGroup l a s [x] final vs) : vs = [some (s.mem.cell p)] := by
  cases g with
  | cons _ _ _ fire rest =>
    cases rest
    obtain ⟨act, ev, dat⟩ := x
    simp only at hx hd
    subst hx hd
    cases fire
    rfl

/-- The program of a thread never leaves an error state. -/
theorem progP_error (plan : Ops.FillPlan) (C N r tx : Nat) (e : String) (σ : DistState) :
    (progP plan C N r tx).next (.error e) σ = .finish := rfl

private theorem cursor_emit {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (hc : (Next.emitGroup h t k).cursor = some c) : c = .waiting h t k := by
  simp only [Next.cursor, Option.some.injEq] at hc; exact hc.symm

theorem pcReach_started {P : Type} {l : Launch P} {a : Agent} {c : VeriTile.Dist.Cursor P}
    (h : PCReach l a c) : ∃ pc, l.start a = some pc := by
  induction h with
  | start h => exact ⟨_, h⟩
  | next _ _ ih => exact ih
  | fire _ _ ih => exact ih

/-- #2804 F21. The `DD:208` arrival alone, with the footprints of the segments after it. -/
theorem k2'_of_arr {v C N r tx : Nat} {q : Cursor} {σ : DistState}
    (h : ArrRound (plan128 v) C N r tx (TailP (plan128 v) C N r tx 0) q σ) :
    ∃ k, (prog v C N r tx).next (.ok q) σ = .emitGroup (eRel r tx) [] k ∧ K2' v C N r tx k := by
  obtain ⟨k, hk, hK⟩ := h
  refine ⟨k, hk, fun vs => ?_⟩
  obtain ⟨p3, hp3, hc3, ha3, h3⟩ := hK vs
  refine ⟨p3, hp3, segOwn_nil hc3 ha3, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, h4⟩ := h3 σ1
  refine ⟨k2, hk2, fun ws => ?_⟩
  obtain ⟨p4, hp4, ht4, hs4, hpe4, hsc4, h5⟩ := h4 ws
  refine ⟨p4, hp4, segOwn_tail v C N r tx ht4 hs4 hpe4 hsc4, fun σ2 => ⟨fun hlt => ?_, (h5 σ2).2⟩⟩
  obtain ⟨k', hk', hok, herr⟩ := (h5 σ2).1 hlt
  exact ⟨k', hk', fun cell w hw =>
    ⟨_, (hok cell w hw).1, segOwn_wb v C N r tx (p4.frame σ2) hw hsc4, (hok cell w hw).2⟩, herr⟩

/-- #2804 F21. At `Q2`, the word release alone if `tx < N`, else the arrival alone. -/
theorem q2_next {v C N r tx : Nat} {q : Cursor} (hQ : Q2 v C N r tx q) (σ : DistState) :
    (tx < N → ∃ k, (prog v C N r tx).next (.ok q) σ = .emitGroup (xRel N r tx) [] k ∧
      KW v C N r tx k) ∧
    (N ≤ tx → ∃ k, (prog v C N r tx).next (.ok q) σ = .emitGroup (eRel r tx) [] k ∧
      K2' v C N r tx k) := by
  refine ⟨fun hlt => ?_, fun hle => k2'_of_arr ((hQ.1 σ).2 hle)⟩
  obtain ⟨k0, h0, hk0⟩ := (hQ.1 σ).1 hlt
  refine ⟨k0, h0, fun vs => ?_⟩
  obtain ⟨p', h1, h2, h3, h4⟩ := hk0 vs
  exact ⟨p', h1, segOwn_nil h2 h3, fun σ' => k2'_of_arr (h4 σ')⟩

/-- `DD:201` and `DD:208` from the start, with the footprint of every segment on the way. -/
theorem genK24P_K1 (v : Nat) {C N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hcount : 128 * N < 2 ^ 31) (σ₀ σ : DistState) :
    ∃ k1, (prog v C N r tx).next (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])) σ =
      .emitGroup (eArr r tx) [] k1 ∧ K1 v C N r tx k1 := by
  obtain ⟨k1, e1, h1⟩ := genK24P_dd201 (plan128 v) C r tx hr htx hcount σ σ₀
  refine ⟨k1, e1, fun vs => ?_⟩
  obtain ⟨p1, hp1, hc1, ha1, h2⟩ := h1 vs
  refine ⟨p1, hp1, segOwn_nil hc1 ha1, fun σ1 => ?_⟩
  obtain ⟨k2, e2, h3⟩ := h2 σ1
  refine ⟨k2, e2, fun ws => ?_⟩
  obtain ⟨p2, hp2, ht, hsig, hpend, hterm, hv, hkey, hc, hph, hw, l1, l2, l3, l4, hb, hsc⟩ := h3 ws
  refine ⟨p2, hp2, segOwn_clears v C N r tx htx ht hsig hpend (ctrlBound_of C N r hb) hsc,
    fun σ2 => ?_, segZero_clears v C N r tx htx ht hsig hpend (ctrlBound_of C N r hb)⟩
  obtain ⟨f, hf, -⟩ := genK24P_clears_after v C N r tx htx ht hsig hpend (ctrlBound_of C N r hb) σ2
  exact genK24P_dd208_tail _ C r tx 0 hr p2 ht hsig hpend hterm hv hkey hc hph hw l1 l2 l3 l4 σ2 f hf
    hsc

/-- **Every reachable program state of a generated thread is a stage**, and every ready stage
has a segment on the thread's own cells (`SegOwn`). -/
theorem genK24P_stage (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N r tx : Nat}
    (hr : r < N) (hN : N < int32Limit) (htx : tx < 128) (hσ : σ₀.numRanks = N)
    (hcount : 128 * N < 2 ^ 31) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK24NLaunch (plan128 v) env σ₀ C N) (genAgent r tx) c) :
    Stage v C N r tx σ₀ c := by
  induction h with
  | start h =>
    obtain ⟨hst, -, -⟩ := genK24P_thread_run_fill v env hr hN htx hσ hcount
    rw [hst, Option.some.injEq] at h
    subst h
    exact .start
  | @next pc σ c _ hc ih =>
    obtain ⟨-, hprog, -⟩ := genK24P_thread_run_fill v env hr hN htx hσ hcount
    rw [hprog] at hc
    cases ih with
    | start =>
      obtain ⟨k, hk, hK⟩ := genK24P_K1 v hr htx hcount σ₀ σ
      rw [hk] at hc; rw [cursor_emit hc]; exact .arr hK
    | q1 _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .wait1 hK
    | q2 _ hQ =>
      by_cases hlt : tx < N
      · obtain ⟨k, hk, hK⟩ := (q2_next hQ σ).1 hlt
        rw [hk] at hc; rw [cursor_emit hc]; exact .wrel hlt hK
      · obtain ⟨k, hk, hK⟩ := (q2_next hQ σ).2 (Nat.le_of_not_lt hlt)
        rw [hk] at hc; rw [cursor_emit hc]; exact .rel hK
    | qa _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .rel hK
    | q3 _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .wait2 hK
    | q4 _ hQ =>
      by_cases hlt : tx < N
      · obtain ⟨k, hk, hK⟩ := (hQ σ).1 hlt
        rw [hk] at hc; rw [cursor_emit hc]; exact .ld hlt hK
      · obtain ⟨k, hk, hK⟩ := (hQ σ).2 (Nat.le_of_not_lt hlt)
        rw [hk] at hc; rw [cursor_emit hc]; exact .sync0 hK
    | sf _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .sync0 hK
    | sr1 _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .sync1 hK
    | fin _ hQ => rw [hQ.2.2.2 σ] at hc; cases hc
    | err => rw [progP_error] at hc; cases hc
  | @fire hh t k s final vs _ hg ih =>
    cases ih with
    | arr hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .q1 hS hQ
    | wait1 hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .q2 hS hQ
    | wrel _ hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .qa hS hQ
    | rel hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .q3 hS hQ
    | wait2 hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .q4 hS hQ
    | ld hlt hK =>
      rw [fireGroup_load rfl rfl hg]
      cases hv : MemCut.loadValue (s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩) with
      | ok w => obtain ⟨q, hq, hS, hQ⟩ := hK.1 _ w hv; rw [hq]; exact .sf hS hQ
      | error e => rw [hK.2 _ e hv]; exact .err
    | sync0 hK => obtain ⟨p, hp, hc, ha, hQ⟩ := hK vs; rw [hp]; exact .sr1 (segOwn_nil hc ha) hQ
    | sync1 hK =>
      obtain ⟨p, hp, hQ⟩ := hK vs
      rw [hp]; exact .fin (segOwn_fin hQ.1 hQ.2.1) hQ

/-! ## Runs of the generated launch -/

/-- A block-barrier half is a generated event. -/
theorem genEvent_half (N : Nat) (c : VeriTile.Dist.Cta) (k : Nat) :
    GenK24PEvent N (SyncCut.half c 128 k) := by
  have h : ∃ c' k', SyncCut.half c 128 k = SyncCut.half c' 128 k' := ⟨c, k, rfl⟩
  simp only [GenK24PEvent, h, or_true]

/-- **The members of a reachable group.** Every member of a group that a program state of the
generated launch (plan `plan128 v`) reachable by agent `a` issues is issued by thread `tx < 128`
of a rank `r < N`, as its own actor, and is one of the generated events (`GenK24PEvent`). -/
theorem genK24P_group_events (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {a : Agent}
    {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : PCReach (genK24NLaunch (plan128 v) env σ₀ C N) a (.waiting h t k)) {x : Emission}
    (hx : x ∈ h :: t) :
    ∃ r tx, r < N ∧ tx < 128 ∧ a = genAgent r tx ∧ x.actor = genAgent r tx ∧
      GenK24PEvent N x.event := by
  obtain ⟨pc, hst⟩ := pcReach_started hpc
  obtain ⟨r, tx, hr, htx, rfl⟩ := genK24P_start_some hst
  refine ⟨r, tx, hr, htx, rfl, ?_⟩
  cases genK24P_stage v env hr hN htx hσ hcount hpc with
  | arr _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, .inl ⟨_, rfl⟩⟩
  | wait1 _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, .inr (.inl ⟨_, rfl⟩)⟩
  | wrel _ _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, .inr (.inr (.inl ⟨r, tx, rfl⟩))⟩
  | rel _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, .inl ⟨_, rfl⟩⟩
  | wait2 _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, .inr (.inl ⟨_, rfl⟩)⟩
  | ld _ _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, .inr (.inr (.inr (.inl ⟨r, tx, rfl⟩)))⟩
  | sync0 _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, genEvent_half N ⟨r, [0]⟩ (2 * 0)⟩
  | sync1 _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, genEvent_half N ⟨r, [0]⟩ (2 * 0 + 1)⟩

/-- **Run-level events.** In every run of `genK24NLaunch` (plan `plan128 v`) from any state, every
issued occurrence is issued by thread `tx < 128` of a rank `r < N`, as its own actor, and is one
of the generated events (`GenK24PEvent`). -/
theorem genK24P_run_events (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {a : Agent} {x : Emission} (ho : Occurrence.issued a x ∈ f.history) :
    ∃ r tx, r < N ∧ tx < 128 ∧ a = genAgent r tx ∧ x.actor = genAgent r tx ∧
      GenK24PEvent N x.event := by
  obtain ⟨h, t, k, hpc, hx⟩ := (run_reach run).2 _ ho
  exact genK24P_group_events v env hN hσ hcount hpc hx

/-- **The run-level form of `gen_reads_no_extra`.** No issued occurrence of any run of the
generated launch reads an extra cell. -/
theorem genK24P_run_reads_no_extra (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N : Nat} (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {a : Agent} {x : Emission} (ho : Occurrence.issued a x ∈ f.history) {p : Addr}
    (hp : ExtraCell C N p) : ¬ ReadsCell x.event p := by
  obtain ⟨-, -, -, -, -, -, he⟩ := genK24P_run_events v env hN hσ hcount run ho
  exact gen_reads_no_extra he hp

/-- **Option (a), the event half (UNSIGNED; drop if the owner picks (b) or (c)).** Every access
of an issued occurrence of any run of the generated launch that writes is to a `barrier_signal`
word: events write neither a hand control word, an extra cell nor a `barrier_acq` cell. -/
theorem genK24P_frame_events (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {a : Agent} {x : Emission} (ho : Occurrence.issued a x ∈ f.history) {kind : AccessKind}
    {p : Addr} {m : VeriTile.Dist.Mode} (hm : (kind, p, m) ∈ x.event.accesses)
    (hw : kind.writes = Bool.true) : ∃ r t, p = ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
  obtain ⟨-, -, -, -, -, -, he⟩ := genK24P_run_events v env hN hσ hcount run ho
  rcases he with ⟨m', he⟩ | ⟨n, he⟩ | ⟨r, d, he⟩ | ⟨r, tx, he⟩ | ⟨c, k, he⟩ <;> rw [he] at hm
  · simp [Event.accesses, Bump.accesses, BlocksCut.counter] at hm
  · simp [Event.accesses, BlocksCut.counter] at hm
  · simp only [BlocksCut.wordRelease, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at hm
    obtain ⟨-, rfl, -⟩ := hm
    exact ⟨d, r, by simp [BlocksCut.wordOn, barrierView]⟩
  · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨rfl, -, -⟩ := hm
    cases hw
  · unfold SyncCut.half at hm
    split at hm <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hm

/-! ## The patched-220 load of a counting-view word (#2804 F1c, DL-155)

Round 5 found that the patched-220 `T.ld` refused every natural-number cell, so no run could
complete. With F1c, `MemCut.loadValue` reads a counting-view cell below `2^32` back as the int32
of its 32 bits. The pre-F1c statement `genK24P_ld_nat_error` no longer typechecks (the load now
succeeds on such a cell) and is dropped; `genK24P_ld_word_ok` replaces it. -/

/-- **F1c.** `T.ld` reads a counting-view word below `2^32` (the cell a `DD:208` word release
stores) back as the int32 of its 32 bits. -/
theorem loadValue_word {n : Nat} (hn : n < 2 ^ 32) :
    MemCut.loadValue (.of .nat n) = .ok (MemCut.literal (BitVec.ofNat 32 n).toInt) := by
  have h3 : n < 4294967296 := by omega
  simp [MemCut.loadValue, VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs, h3]

/-- A counting-view cell at or above `2^32` is still refused. -/
theorem loadValue_word_big {n : Nat} (hn : 2 ^ 32 ≤ n) :
    MemCut.loadValue (.of .nat n) = .error "ld result outside int32" := by
  have h3 : ¬ n < 4294967296 := by omega
  simp [MemCut.loadValue, VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs, h3]

/-- **Item 4 rechecked: the load succeeds.** At the patched-220 load stage, a loaded
counting-view word below `2^32` continues to the write-back, patched 221 and the finish (`SF`). -/
theorem genK24P_ld_word_ok {v C N r tx : Nat} {σ₀ : DistState}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : Stage v C N r tx σ₀ (.waiting (eLd r tx) [] k)) {n : Nat} (hn : n < 2 ^ 32) :
    ∃ q, k [some (.of .nat n)] = .ok q ∧ SF v C N r tx q := by
  cases h with
  | ld _ hK =>
    obtain ⟨q, hq, -, hS⟩ := hK.1 _ _ (loadValue_word hn)
    exact ⟨q, hq, hS⟩

/-- At the patched-220 load stage, a counting-view word at or above `2^32` leaves the thread in
an error state (`genK24P_error_stuck`). -/
theorem genK24P_ld_word_big {v C N r tx : Nat} {σ₀ : DistState}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : Stage v C N r tx σ₀ (.waiting (eLd r tx) [] k)) {n : Nat} (hn : 2 ^ 32 ≤ n) :
    k [some (.of .nat n)] = .error "ld result outside int32" := by
  cases h with
  | ld _ hK => exact hK.2 _ _ (loadValue_word_big hn)

/-- **The word counter does not wrap.** The DL-140 word release adds `1` to the counting view
without reduction mod `2^32` (`SignalOp.apply`), so a word that holds `-1` (`2^32 - 1`) becomes
`2^32`, which the load refuses. -/
theorem genK24P_word_no_wrap :
    MemCut.loadValue (.of .nat (SignalOp.add.apply (2 ^ 32 - 1) 1)) =
      .error "ld result outside int32" :=
  loadValue_word_big (by simp [SignalOp.apply])

/-- **What F1c does not cover: an int32-typed word blocks the release.** A word counter reads its
cell in the counting view only (`Machine.count?`), so on a word whose cell holds an `.int` (an
int32 tensor as the host writes it) the count is undefined. -/
theorem word_count_int {s : Machine} {init : Counter → Nat} {p : Addr} {i : Int}
    (h : s.mem.cell p = .of .int i) : s.count? init (.word p) = none := by
  simp [Machine.count?, h, VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs]

/-- The `DD:208` word release of thread `tx` of rank `r` into rank `d` never fires while its word
holds an `.int` cell. Its group is the `DD:208` release arrival (`tRel`), so that arrival never
fires either, and no thread passes the `DD:208` return. -/
theorem genK24P_word_release_blocked {P : Type} {l : Launch P} {s : Machine} {a : Agent}
    {N r d : Nat} {i : Int} {mem : DistState} {pend : List Outstanding}
    {v : Option VeriTile.Triton.MemCell}
    (h : s.mem.cell (BlocksCut.wordOn (barrierView N r).base 1 r d) = .of .int i) :
    ¬ Fire l s ⟨a, BlocksCut.wordRelease (barrierView N r).base 1 r d, .noValue⟩ mem pend v := by
  intro hf
  simp only [BlocksCut.wordRelease] at hf
  cases hf with
  | bump _ _ old read =>
    have := read rfl
    rw [word_count_int h] at this
    cases this

/-- A thread in an error state never steps again (its segment never runs). -/
theorem genK24P_error_stuck (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N r tx : Nat} (hr : r < N) (htx : tx < 128) {s t : Config (Except String Cursor)}
    {e : String} (hs : s.pc (genAgent r tx) = some (.ready (.error e))) :
    ¬ step (genK24NLaunch plan env σ₀ C N) s (.agent (genAgent r tx)) t := by
  intro st
  cases st with
  | segment atPC code _ _ success =>
    rw [hs, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at atPC
    subst atPC code
    rw [genK24P_program plan env σ₀ hr htx] at success
    cases success
  | fire atPC _ _ => rw [hs] at atPC; cases atPC

/-! ## Step 3: DRF through happens-before, the event half -/

/-- A generated event is not an initiation: the generated launch issues no transfer. -/
theorem genEvent_not_initiate {N : Nat} {e : Event} (he : GenK24PEvent N e) (t : Transfer) :
    e ≠ .initiate t := by
  intro h
  rcases he with ⟨m, rfl⟩ | ⟨n, rfl⟩ | ⟨r, d, rfl⟩ | ⟨r, tx, rfl⟩ | ⟨c, k, rfl⟩
  · cases h
  · cases h
  · cases h
  · cases h
  · unfold SyncCut.half at h; split at h <;> cases h

/-- A group of non-initiation events leaves the pending transfers unchanged. -/
theorem fireGroup_pending {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup l a s es final vs) (hes : ∀ x ∈ es, ∀ t, x.event ≠ .initiate t) :
    final.pending = s.pending := by
  induction g with
  | nil => rfl
  | @cons _ x _ _ _ _ _ _ _ _ _ fire _ ih =>
    rw [ih (fun x hx => hes x (List.mem_cons_of_mem _ hx))]
    have h0 := hes x List.mem_cons_self
    cases fire <;> first | rfl | exact absurd rfl (h0 _)

/-- **No transfer in any run.** In every run of the generated launch, nothing is pending and the
history holds no delivery. -/
theorem genK24P_run_no_delivery (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    f.pending = [] ∧ ∀ a t i, Occurrence.delivered a t i ∉ f.history := by
  suffices ∀ s, RunReach (genK24NLaunch (plan128 v) env σ₀ C N) s → s.pending = [] →
      (∀ a t i, Occurrence.delivered a t i ∉ s.history) → ∀ {sched f},
      Run (genK24NLaunch (plan128 v) env σ₀ C N) s sched f →
      f.pending = [] ∧ ∀ a t i, Occurrence.delivered a t i ∉ f.history from
    this _ (runReach_initial _ σ) rfl (by intro a t i h; cases h) run
  intro s hs hp hd sched f run
  induction run with
  | nil => exact ⟨hp, hd⟩
  | cons st _ ih =>
    refine ih (runReach_step hs st) ?_ ?_
    · cases st with
      | segment => exact hp
      | fire atPC _ events =>
        refine (fireGroup_pending events fun x hx t => ?_).trans hp
        obtain ⟨-, -, -, -, -, -, he⟩ := genK24P_group_events v env hN hσ hcount (hs.1 _ _ atPC) hx
        exact genEvent_not_initiate he t
      | deliver outstanding => rw [hp] at outstanding; simp at outstanding
    · cases st with
      | segment =>
        intro a t i h
        simp only [List.mem_append, List.mem_singleton] at h
        rcases h with h | h
        · exact hd _ _ _ h
        · cases h
      | fire atPC _ events =>
        intro a t i h
        rw [fireGroup_history events] at h
        simp only [List.mem_append, List.mem_map] at h
        rcases h with h | ⟨x, -, hx⟩
        · exact hd _ _ _ h
        · cases hx
      | deliver outstanding => rw [hp] at outstanding; simp at outstanding

/-- Every access of an issued occurrence of a run is a system-scope atomic: a DL-140 word
release or the patched-220 load. The rendezvous counter and the block phase object are not
memory cells. -/
theorem genK24P_event_atomic (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {a : Agent} {x : Emission} (ho : Occurrence.issued a x ∈ f.history) {kind : AccessKind}
    {p : Addr} {m : VeriTile.Dist.Mode} (hm : (kind, p, m) ∈ x.event.accesses) :
    ∃ o, m = .atomic .sys o := by
  obtain ⟨-, -, -, -, -, -, he⟩ := genK24P_run_events v env hN hσ hcount run ho
  rcases he with ⟨m', he⟩ | ⟨n, he⟩ | ⟨r, d, he⟩ | ⟨r, tx, he⟩ | ⟨c, k, he⟩ <;> rw [he] at hm
  · simp [Event.accesses, Bump.accesses, BlocksCut.counter] at hm
  · simp [Event.accesses, BlocksCut.counter] at hm
  · simp only [BlocksCut.wordRelease, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at hm
    exact ⟨_, hm.2.2⟩
  · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    exact ⟨_, hm.2.2⟩
  · unfold SyncCut.half at hm
    split at hm <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hm

/-- **Step 3, the event half of DRF.** In every run of the generated launch, two accesses to one
cell by occurrences that are not segments are atomic with respect to each other (both are
system-scope atomics), so no such pair is a data race (`DataRace` needs
`¬ Mode.AtomicFor`), whatever happens-before orders. -/
theorem genK24P_events_atomicFor (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {i j : Nat} {x y : Occurrence} (hi : f.history[i]? = some x) (hj : f.history[j]? = some y)
    (hxs : ∀ a r w, x ≠ .segment a r w) (hys : ∀ a r w, y ≠ .segment a r w)
    {p : Addr} {kind kind' : AccessKind} {m m' : VeriTile.Dist.Mode}
    (hx : x.access p kind m) (hy : y.access p kind' m') :
    Mode.AtomicFor x.owner y.owner m m' := by
  obtain ⟨-, hd⟩ := genK24P_run_no_delivery v env hN hσ hcount run
  have key : ∀ (z : Occurrence) (n : Nat) (kind : AccessKind) (m : VeriTile.Dist.Mode),
      f.history[n]? = some z → (∀ a r w, z ≠ .segment a r w) → z.access p kind m →
      ∃ o, m = .atomic .sys o := by
    intro z n kind m hz hzs hza
    have hmem : z ∈ f.history := List.mem_of_getElem? hz
    cases z with
    | segment a r w => exact absurd rfl (hzs a r w)
    | issued a e => exact genK24P_event_atomic v env hN hσ hcount run hmem hza
    | delivered a t s => exact absurd hmem (hd a t s)
  obtain ⟨o, rfl⟩ := key x i kind m hi hxs hx
  obtain ⟨o', rfl⟩ := key y j kind' m' hj hys hy
  exact ⟨trivial, trivial⟩

/-- **Happens-before from the word release to the load.** In any history, when the patched-220
load of thread `t` of rank `r` at `j` reads from the DL-140 word release of thread `r` of rank
`t` at `i`, the release happens before the load for the cell `barrier_signal[t]` of rank `r`
(`genK24P_word_edge`). -/
theorem genK24P_word_hb (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N r t : Nat) {h : History} {i j : Nat}
    (hrel : (h[i]? >>= Occurrence.event?) =
      some (genAgent t r, BlocksCut.wordRelease (barrierView N t).base 1 t r))
    (hacq : (h[j]? >>= Occurrence.event?) =
      some (genAgent r t, .access .load ⟨.global r, ⟨"barrier_signal"⟩, t⟩ (.atomic .sys .acquire)))
    (hrf : ReadsFrom h i j (.word (BlocksCut.wordOn (barrierView N t).base 1 t r))) :
    HB (genK24NLaunch plan env σ₀ C N) h ⟨.global r, ⟨"barrier_signal"⟩, t⟩ i j :=
  SyncEdge.hb_of_readsFrom (genK24P_word_edge _ N r t) hrel hacq rfl hrf

/-! ## Step 1: segment footprints over runs -/

/-- **Step 1.** In every run of the generated launch, every segment occurrence is run by thread
`tx < 128` of a rank `r < N`, and every cell it reads or writes is the thread's own (`OwnCell`):
its share of the four control tensors (the clears) or one of its thread-local cells (the
`barrier_acq[0]` write-back, a pending result). -/
theorem genK24P_run_segments (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {a : Agent} {rd wr : Set Addr} (ho : Occurrence.segment a rd wr ∈ f.history) :
    ∃ r tx, r < N ∧ tx < 128 ∧ a = genAgent r tx ∧ (∀ p ∈ rd, OwnCell v C N r tx p) ∧
      ∀ p ∈ wr, OwnCell v C N r tx p := by
  obtain ⟨pc, m, m', hpc, -, rfl, rfl⟩ := (run_reach run).2 _ ho
  obtain ⟨pc0, hst⟩ := pcReach_started hpc
  obtain ⟨r, tx, hr, htx, rfl⟩ := genK24P_start_some hst
  refine ⟨r, tx, hr, htx, rfl, ?_⟩
  have hprog : (genK24NLaunch (plan128 v) env σ₀ C N).program (genAgent r tx) = prog v C N r tx :=
    genK24P_program _ env σ₀ hr htx
  rw [hprog]
  cases genK24P_stage v env hr hN htx hσ hcount hpc with
  | start => exact (segOwn_start v C N r tx σ₀).1 m
  | q1 hS _ => exact hS.1 m
  | q2 hS _ => exact hS.1 m
  | qa hS _ => exact hS.1 m
  | q3 hS _ => exact hS.1 m
  | q4 hS _ => exact hS.1 m
  | sf hS _ => exact hS.1 m
  | sr1 hS _ => exact hS.1 m
  | fin hS _ => exact hS.1 m
  | err => exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩

/-- The cells of a share are cells of rank `r`'s control tensors. -/
theorem clearedBy_addr {v C N r tx : Nat} {p : Addr} (h : ClearedBy v C N r tx p) :
    ∃ region ∈ ctrlRegions, p.space = .global r ∧ p.region = ⟨region⟩ ∧
      p ∈ Ops.fillShare (ctrlView C N r region) 0 128 v tx := by
  obtain ⟨region, hreg, hp⟩ := h
  obtain ⟨c, -, s, -, -, he⟩ := (genK24P_mem_clearShare region).1 hp
  refine ⟨region, hreg, ?_, ?_, hp⟩ <;> rw [← he] <;> rfl

/-- **Two threads share no own cell** (`genK24P_clearShare_disjoint` for the shares; thread-local
cells name their thread). -/
theorem ownCell_unique {v C N r tx r' tx' : Nat} {p : Addr} (h : OwnCell v C N r tx p)
    (h' : OwnCell v C N r' tx' p) : r = r' ∧ tx = tx' := by
  rcases h with h | h <;> rcases h' with h' | h'
  · obtain ⟨g, -, hs, hg, hp⟩ := clearedBy_addr h
    obtain ⟨g', -, hs', hg', hp'⟩ := clearedBy_addr h'
    rw [hs] at hs'
    cases hs'
    rw [hg] at hg'
    cases hg'
    refine ⟨rfl, Classical.byContradiction fun hne => ?_⟩
    exact genK24P_clearShare_disjoint g hne hp hp'
  · obtain ⟨-, -, hs, -⟩ := clearedBy_addr h
    rw [hs] at h'; cases h'
  · obtain ⟨-, -, hs, -⟩ := clearedBy_addr h'
    rw [hs] at h; cases h
  · rw [h] at h'; cases h'; exact ⟨rfl, rfl⟩

/-- No own cell is a `barrier_signal` word. -/
theorem ownCell_not_word {v C N r tx r' t : Nat} :
    ¬ OwnCell v C N r tx ⟨.global r', ⟨"barrier_signal"⟩, t⟩ := by
  rintro (h | h)
  · obtain ⟨g, hg, -, hn, -⟩ := clearedBy_addr h
    cases hn
    simp [ctrlRegions] at hg
  · cases h

/-- Every access of an issued occurrence of a run is to a `barrier_signal` word. -/
theorem genK24P_event_cells (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {a : Agent} {x : Emission} (ho : Occurrence.issued a x ∈ f.history) {kind : AccessKind}
    {p : Addr} {m : VeriTile.Dist.Mode} (hm : (kind, p, m) ∈ x.event.accesses) :
    ∃ r t, p = ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
  obtain ⟨-, -, -, -, -, -, he⟩ := genK24P_run_events v env hN hσ hcount run ho
  rcases he with ⟨m', he⟩ | ⟨n, he⟩ | ⟨r, d, he⟩ | ⟨r, tx, he⟩ | ⟨c, k, he⟩ <;> rw [he] at hm
  · simp [Event.accesses, Bump.accesses, BlocksCut.counter] at hm
  · simp [Event.accesses, BlocksCut.counter] at hm
  · simp only [BlocksCut.wordRelease, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at hm
    obtain ⟨-, rfl, -⟩ := hm
    exact ⟨d, r, by simp [BlocksCut.wordOn, barrierView]⟩
  · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨-, rfl, -⟩ := hm
    exact ⟨r, tx, rfl⟩
  · unfold SyncCut.half at hm
    split at hm <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hm

/-- An access of a segment occurrence is to a cell of its footprint. -/
theorem segment_access {a : Agent} {rd wr : Set Addr} {p : Addr} {k : AccessKind}
    {m : VeriTile.Dist.Mode} (h : (Occurrence.segment a rd wr).access p k m) : p ∈ rd ∨ p ∈ wr := by
  cases k <;> cases m <;> simp only [Occurrence.access] at h <;> first | exact .inl h | exact .inr h

/-- **The occurrences of a run.** Each is a segment of thread `tx` of rank `r` on its own cells,
or an issued event of that thread, as its actor, on `barrier_signal` words only. -/
theorem genK24P_occ (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {z : Occurrence} (hz : z ∈ f.history) :
    ∃ r tx, r < N ∧ tx < 128 ∧ z.program? = some (genAgent r tx) ∧
      z.owner = genAgent r tx ∧
      ((∃ rd wr, z = .segment (genAgent r tx) rd wr ∧ (∀ p ∈ rd, OwnCell v C N r tx p) ∧
          ∀ p ∈ wr, OwnCell v C N r tx p) ∨
        ((∀ a rd wr, z ≠ .segment a rd wr) ∧ ∀ p k m, z.access p k m →
          ∃ r' t, p = ⟨.global r', ⟨"barrier_signal"⟩, t⟩)) := by
  cases z with
  | segment a rd wr =>
    obtain ⟨r, tx, hr, htx, rfl, h1, h2⟩ := genK24P_run_segments v env hN hσ hcount run hz
    exact ⟨r, tx, hr, htx, rfl, rfl, .inl ⟨rd, wr, rfl, h1, h2⟩⟩
  | issued a x =>
    obtain ⟨r, tx, hr, htx, rfl, hact, -⟩ := genK24P_run_events v env hN hσ hcount run hz
    refine ⟨r, tx, hr, htx, rfl, hact, .inr ⟨(fun _ _ _ h => by cases h), fun p k m hm => ?_⟩⟩
    exact genK24P_event_cells v env hN hσ hcount run hz hm
  | delivered a t i =>
    exact absurd hz ((genK24P_run_no_delivery v env hN hσ hcount run).2 a t i)

/-! ## Step 2: DRF of the generated launch -/

/-- **DRF of the generated launch (UNSIGNED).** No run of `genK24NLaunch` (plan `plan128 v`)
from any state has a data race. Segment pairs: two threads' own cells are disjoint
(`ownCell_unique`, from `genK24P_clearShare_disjoint`) and no own cell is a `barrier_signal`
word, so a racing pair is one thread's, ordered by program order. Event pairs:
`genK24P_events_atomicFor`. -/
theorem genK24P_drf (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (σ : DistState) :
    DRF (genK24NLaunch (plan128 v) env σ₀ C N) σ := by
  intro sched f run hrace
  obtain ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, hax, hay, -, hna, hnhb⟩ := hrace
  obtain ⟨r1, t1, -, -, hp1, -, c1⟩ :=
    genK24P_occ v env hN hσ hcount run (List.mem_of_getElem? hx)
  obtain ⟨r2, t2, -, -, hp2, -, c2⟩ :=
    genK24P_occ v env hN hσ hcount run (List.mem_of_getElem? hy)
  by_cases hsame : r1 = r2 ∧ t1 = t2
  · obtain ⟨rfl, rfl⟩ := hsame
    exact hnhb (.single ⟨x, y, hx, hy, hij, .inl ⟨_, hp1, hp2⟩⟩)
  · rcases c1 with ⟨rd, wr, rfl, hr1, hw1⟩ | ⟨hs1, he1⟩ <;>
      rcases c2 with ⟨rd', wr', rfl, hr2, hw2⟩ | ⟨hs2, he2⟩
    · have o1 : OwnCell v C N r1 t1 p := (segment_access hax).elim (hr1 p) (hw1 p)
      have o2 : OwnCell v C N r2 t2 p := (segment_access hay).elim (hr2 p) (hw2 p)
      exact hsame (ownCell_unique o1 o2)
    · have o1 : OwnCell v C N r1 t1 p := (segment_access hax).elim (hr1 p) (hw1 p)
      obtain ⟨_, _, rfl⟩ := he2 _ _ _ hay
      exact ownCell_not_word o1
    · have o2 : OwnCell v C N r2 t2 p := (segment_access hay).elim (hr2 p) (hw2 p)
      obtain ⟨_, _, rfl⟩ := he1 _ _ _ hax
      exact ownCell_not_word o2
    · exact hna (genK24P_events_atomicFor v env hN hσ hcount run hx hy hs1 hs2 hax hay)

/-! ## Step 3: the frame, option (a) (UNSIGNED; drop if the owner picks (b) or (c)) -/

/-- **Option (a), both halves (UNSIGNED; drop if the owner picks (b) or (c)).** Every write of
every run of the generated launch is a `barrier_signal` word (the `DD:208` word release), the
writer's share of a control tensor (the clears), or a thread-local cell of the writer (the
`barrier_acq[0]` write-back): no hand control word outside the writer's share, no extra cell
outside it, and no other `barrier_acq` cell. -/
theorem genK24P_frame (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {z : Occurrence} (hz : z ∈ f.history) {p : Addr} {kind : AccessKind}
    {m : VeriTile.Dist.Mode} (hacc : z.access p kind m) (hw : kind.writes = Bool.true) :
    (∃ r t, p = ⟨.global r, ⟨"barrier_signal"⟩, t⟩) ∨
      ∃ r tx, r < N ∧ tx < 128 ∧ z.owner = genAgent r tx ∧
        (ClearedBy v C N r tx p ∨ p.space = .local ⟨r, [0]⟩ tx) := by
  obtain ⟨r, tx, hr, htx, -, how, c⟩ := genK24P_occ v env hN hσ hcount run hz
  rcases c with ⟨rd, wr, rfl, hr1, hw1⟩ | ⟨-, he⟩
  · exact .inr ⟨r, tx, hr, htx, how, (segment_access hacc).elim (hr1 p) (hw1 p)⟩
  · exact .inl (he _ _ _ hacc)

/-! ## Piece 3, first half: the only writer of a word -/

/-- **Piece 3, the writer of a word.** In every run of the generated launch, every write to
`barrier_signal[t]` of rank `r` is the `DD:208` word release of thread `r` of rank `t`, issued by
that thread as its own actor, and `r < N`, `t < N`. Segments never touch a word
(`ownCell_not_word`); of the generated events only the word release writes. -/
theorem genK24P_word_writer (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {z : Occurrence} (hz : z ∈ f.history) {r t : Nat} {kind : AccessKind} {m : VeriTile.Dist.Mode}
    (hacc : z.access ⟨.global r, ⟨"barrier_signal"⟩, t⟩ kind m) (hw : kind.writes = Bool.true) :
    t < N ∧ r < N ∧ ∃ x, z = .issued (genAgent t r) x ∧ x.actor = genAgent t r ∧
      x.event = BlocksCut.wordRelease (barrierView N t).base 1 t r ∧ x.data = .noValue := by
  obtain ⟨r1, t1, -, -, -, -, c⟩ := genK24P_occ v env hN hσ hcount run hz
  rcases c with ⟨rd, wr, rfl, hr1, hw1⟩ | ⟨hs, -⟩
  · exact absurd ((segment_access hacc).elim (hr1 _) (hw1 _)) ownCell_not_word
  cases z with
  | segment a rd wr => exact absurd rfl (hs a rd wr)
  | delivered a tr i =>
    exact absurd hz ((genK24P_run_no_delivery v env hN hσ hcount run).2 a tr i)
  | issued a x =>
    obtain ⟨h, t', k, hpc, hx⟩ := (run_reach run).2 _ hz
    obtain ⟨pc, hst⟩ := pcReach_started hpc
    obtain ⟨r', tx', hr', htx', rfl⟩ := genK24P_start_some hst
    have hm : (kind, (⟨.global r, ⟨"barrier_signal"⟩, t⟩ : Addr), m) ∈ x.event.accesses := hacc
    cases genK24P_stage v env hr' hN htx' hσ hcount hpc with
    | arr _ =>
      simp only [List.mem_singleton] at hx; subst hx
      simp [eArr, Event.accesses, Bump.accesses, BlocksCut.counter] at hm
    | wait1 _ =>
      simp only [List.mem_singleton] at hx; subst hx
      simp [eWait1, Event.accesses, BlocksCut.counter] at hm
    | rel _ =>
      simp only [List.mem_singleton] at hx; subst hx
      simp [eRel, Event.accesses, Bump.accesses, BlocksCut.counter] at hm
    | wrel hlt _ =>
      simp only [List.mem_singleton] at hx; subst hx
      simp only [xRel, BlocksCut.wordRelease, Event.accesses, Bump.accesses, List.mem_singleton,
        Prod.mk.injEq, genK24P_word_addr] at hm
      obtain ⟨-, he, -⟩ := hm
      cases he
      exact ⟨hr', hlt, _, rfl, rfl, rfl, rfl⟩
    | wait2 _ =>
      simp only [List.mem_singleton] at hx; subst hx
      simp [eWait2, Event.accesses, BlocksCut.counter] at hm
    | ld _ _ =>
      simp only [List.mem_singleton] at hx; subst hx
      simp only [eLd, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      obtain ⟨rfl, -, -⟩ := hm
      cases hw
    | sync0 _ =>
      simp only [List.mem_singleton] at hx; subst hx
      unfold eSync SyncCut.half at hm
      split at hm <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hm
    | sync1 _ =>
      simp only [List.mem_singleton] at hx; subst hx
      unfold eSync SyncCut.half at hm
      split at hm <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hm

/-! ## Pieces 1 and 2: named premises (F19 not landed)

F19 (#2876) does not discharge them: the K24 source never clears `barrier_signal` (it clears
only the four channel tensors at `DD:203`–`DD:206`), so the words' initial values come from the
host. Pieces 1 and 2 are therefore named launch premises on the state a run starts from, open to
every option the owner may pick (host-written counting-view words, a typing at the signed level,
or a zeroing kernel). They are not discharged. -/

/-- **Launch premise (piece 1).** Every `barrier_signal` word of the launch starts as a
counting-view cell. -/
def K24WordInitCounting (N : Nat) (σ : DistState) : Prop :=
  ∀ r t, r < N → t < N → ∃ n : Nat, σ.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n

/-- **Launch premise (piece 2).** Every `barrier_signal` word starts at most at
`2^32 - 1 - 1`, that is `2^32 - 1` minus the number of releases this launch makes into a word
(one, `genK24P_word_writer`), so the release does not reach `2^32` (`genK24P_word_no_wrap`). -/
def K24WordInitBound (N : Nat) (σ : DistState) : Prop :=
  ∀ r t (n : Nat), r < N → t < N → σ.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n → n < 2 ^ 32 - 1

/-- Under both premises, a word that holds its initial value plus one release loads at the
patched-220 load stage and the thread continues to the finish. What is still missing for the
run-level claim is that the loaded cell is exactly that value (piece 3, second half). -/
theorem genK24P_released_word_ok {v C N r tx : Nat} {σ₀ σ : DistState}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : Stage v C N r tx σ₀ (.waiting (eLd r tx) [] k)) (hr : r < N) (htx : tx < N)
    (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ) :
    ∃ n q, σ.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = .of .nat n ∧
      k [some (.of .nat (SignalOp.add.apply n 1))] = .ok q ∧ SF v C N r tx q := by
  obtain ⟨n, hn⟩ := h1 r tx hr htx
  have hb := h2 r tx n hr htx hn
  obtain ⟨q, hq, hS⟩ := genK24P_ld_word_ok h (n := SignalOp.add.apply n 1)
    (by simp only [SignalOp.apply]; have h3 : (2 : Nat) ^ 32 - 1 + 1 = 2 ^ 32 := by norm_num
        omega)
  exact ⟨n, q, hn, hq, hS⟩

/-! ## Round 8: the memory frame over runs -/

/-- `o` occurs at most once in `h`. -/
def AtMostOnce {α : Type} (h : List α) (o : α) : Prop :=
  ∀ i j : Nat, h[i]? = some o → h[j]? = some o → i = j

theorem atMostOnce_append {α : Type} {h S : List α} {o : α} (hu : AtMostOnce h o) (hS : o ∉ S) :
    AtMostOnce (h ++ S) o := by
  have key : ∀ i : Nat, (h ++ S)[i]? = some o → h[i]? = some o := by
    intro i hi
    by_cases hl : i < h.length
    · rwa [List.getElem?_append_left hl] at hi
    · rw [List.getElem?_append_right (by omega)] at hi
      exact absurd (List.mem_of_getElem? hi) hS
  intro i j hi hj
  exact hu i j (key i hi) (key j hj)

theorem atMostOnce_new {α : Type} {h S : List α} {o : α} (hn : o ∉ h)
    (hS : ∀ i j : Nat, S[i]? = some o → S[j]? = some o → i = j) : AtMostOnce (h ++ S) o := by
  have key : ∀ i : Nat, (h ++ S)[i]? = some o → h.length ≤ i ∧ S[i - h.length]? = some o := by
    intro i hi
    by_cases hl : i < h.length
    · rw [List.getElem?_append_left hl] at hi
      exact absurd (List.mem_of_getElem? hi) hn
    · rw [List.getElem?_append_right (by omega)] at hi
      exact ⟨by omega, hi⟩
  intro i j hi hj
  obtain ⟨li, si⟩ := key i hi
  obtain ⟨lj, sj⟩ := key j hj
  have := hS _ _ si sj
  omega

open private bumpMem from VeriTile.Dist.Exec in
/-- An event that writes no access to `w` leaves the cell `w` as it was. -/
theorem fire_cell {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pend : List Outstanding} {v : Option VeriTile.Triton.MemCell} (f : Fire l s x mem pend v)
    {w : Addr} (hw : ∀ k p m, (k, p, m) ∈ x.event.accesses → k.writes = Bool.true → p ≠ w) :
    mem.cell w = s.mem.cell w := by
  cases f with
  | load => rfl
  | store a p m v =>
    exact l.cells.read_other _ _ _ _ (Ne.symm (hw .store p m (by simp [Event.accesses]) rfl))
  | update a p m f =>
    exact l.cells.read_other _ _ _ _ (Ne.symm (hw .update p m (by simp [Event.accesses]) rfl))
  | fence => rfl
  | wait => rfl
  | bump a b old read =>
    unfold bumpMem
    split
    · rename_i p hb
      refine l.cells.read_other _ _ _ _ (Ne.symm (hw b.op.kind p b.mode
        (by simp [Event.accesses, Bump.accesses, hb]) ?_))
      cases b.op <;> rfl
    · rfl
  | discardAdd a p n m old read =>
    exact l.cells.read_other _ _ _ _ (Ne.symm (hw .update p m
      (by simp [Event.accesses, Bump.accesses, SignalOp.kind]) rfl))
  | initiate => rfl

/-- A group none of whose members writes `w` leaves the cell `w` as it was. -/
theorem fireGroup_cell {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup l a s es final vs) {w : Addr}
    (hw : ∀ x ∈ es, ∀ k p m, (k, p, m) ∈ x.event.accesses → k.writes = Bool.true → p ≠ w) :
    final.mem.cell w = s.mem.cell w := by
  induction g with
  | nil => rfl
  | cons _ _ _ fire _ ih =>
    rw [ih (fun x hx => hw x (List.mem_cons_of_mem _ hx))]
    exact fire_cell fire (hw _ List.mem_cons_self)

/-- **The segment frame at every cursor.** A segment of a generated thread changes no cell
outside its write footprint. This needs no scoping premise: the `frame` field of the walk's
soundness (`Nested.walk_sound_lib`) holds at every frame; only the `within` field of
`Nested.threadLaunchAt_footprints` needs scoped names. -/
theorem genK24P_seg_frame (v C N r tx : Nat) (pc : Except String Cursor) {σ σ' : DistState}
    (h : ((prog v C N r tx).segment pc).run σ = some σ') {p : Addr}
    (hp : p ∉ ((prog v C N r tx).segment pc).writes σ) : σ'.cell p = σ.cell p := by
  cases pc with
  | error e => simp [prog, progP, Nested.program] at h
  | ok q =>
    have W := Nested.walk_sound_lib
      (contractsSoundAt_threadLibraryAt (genArgsP C N r tx).worker (plan128 v))
      (thread_allocsScoped _ _ _) (genArgsP C N r tx).signalRegion q
    simp only [prog, progP, Nested.program, Fx.segment] at h hp
    cases hr : (Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
        (genLibP (plan128 v) C N r tx)).fx.run {q.frame (.single default) with memory := σ} with
    | error e => simp [hr, Except.toOption] at h
    | ok g =>
      simp only [hr, Except.toOption, Option.map_some, Option.some.injEq] at h
      subst h
      exact W.fx.frame _ g hr p hp

section Phases
variable (v C N r tx : Nat)

/-- The word thread `tx` of rank `r` releases into: `barrier_signal[r]` of rank `tx`. -/
def wordOf : Addr := ⟨.global tx, ⟨"barrier_signal"⟩, r⟩

/-- The stages of `Stage` before the `DD:208` word release (`tx < N`) or, if `N ≤ tx`, the
release arrival fires (#2804 F21). -/
inductive StPre (σ₀ : DistState) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | start : StPre σ₀ (.ready (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])))
  | arr {k} : K1 v C N r tx k → StPre σ₀ (.waiting (eArr r tx) [] k)
  | q1 {q} : SegOwn v C N r tx q → Q1 v C N r tx q → StPre σ₀ (.ready (.ok q))
  | wait1 {k} : K2 v C N r tx k → StPre σ₀ (.waiting (eWait1 N r tx) [] k)
  | q2 {q} : SegOwn v C N r tx q → Q2 v C N r tx q → StPre σ₀ (.ready (.ok q))
  | wrel {k} : tx < N → KW v C N r tx k → StPre σ₀ (.waiting (xRel N r tx) [] k)
  | rel {k} : N ≤ tx → K2' v C N r tx k → StPre σ₀ (.waiting (eRel r tx) [] k)

/-- #2804 F21. The stages of `Stage` after the word release fired and before the release
arrival fires (`tx < N`). -/
inductive StMid : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | qa {q} : tx < N → SegOwn v C N r tx q → QA v C N r tx q → StMid (.ready (.ok q))
  | rel {k} : tx < N → K2' v C N r tx k → StMid (.waiting (eRel r tx) [] k)

/-- The stages of `Stage` after the `DD:208` release arrival fired. -/
inductive StPost : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | q3 {q} : SegOwn v C N r tx q → Q3 v C N r tx q → StPost (.ready (.ok q))
  | wait2 {k} : K3 v C N r tx k → StPost (.waiting (eWait2 N r tx) [] k)
  | q4 {q} : SegOwn v C N r tx q → Q4 v C N r tx q → StPost (.ready (.ok q))
  | ld {k} : tx < N → LdK v C N r tx k → StPost (.waiting (eLd r tx) [] k)
  | sf {q} : SegOwn v C N r tx q → SF v C N r tx q → StPost (.ready (.ok q))
  | sync0 {k} : SyncRest (plan128 v) C N r tx 0 k → StPost (.waiting (eSync r tx (2 * 0)) [] k)
  | sr1 {q} : SegOwn v C N r tx q → SR1 v C N r tx q → StPost (.ready (.ok q))
  | sync1 {k} : SR2 v C N r tx k → StPost (.waiting (eSync r tx (2 * 0 + 1)) [] k)
  | fin {q} : SegOwn v C N r tx q → FinS v C N r tx q → StPost (.ready (.ok q))
  | err {e} : StPost (.ready (.error e))

end Phases

theorem tRel_eq (N r tx : Nat) : tRel N r tx = if tx < N then [xRel N r tx] else [] := by
  unfold tRel xRel; split <;> rfl

theorem stPre_next (v : Nat) {C N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hcount : 128 * N < 2 ^ 31) {σ₀ σ : DistState} {pc : Except String Cursor}
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : StPre v C N r tx σ₀ (.ready pc))
    (hc : ((prog v C N r tx).next pc σ).cursor = some c) : StPre v C N r tx σ₀ c := by
  cases h with
  | start =>
    obtain ⟨k, hk, hK⟩ := genK24P_K1 v hr htx hcount σ₀ σ
    rw [hk] at hc; rw [cursor_emit hc]; exact .arr hK
  | q1 _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .wait1 hK
  | q2 _ hQ =>
    by_cases hlt : tx < N
    · obtain ⟨k, hk, hK⟩ := (q2_next hQ σ).1 hlt
      rw [hk] at hc; rw [cursor_emit hc]; exact .wrel hlt hK
    · have hle := Nat.le_of_not_lt hlt
      obtain ⟨k, hk, hK⟩ := (q2_next hQ σ).2 hle
      rw [hk] at hc; rw [cursor_emit hc]; exact .rel hle hK

theorem stMid_next {v C N r tx : Nat} {σ : DistState} {pc : Except String Cursor}
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : StMid v C N r tx (.ready pc))
    (hc : ((prog v C N r tx).next pc σ).cursor = some c) : StMid v C N r tx c := by
  cases h with
  | qa hlt _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .rel hlt hK

theorem stPost_next (v : Nat) {C N r tx : Nat} {σ : DistState} {pc : Except String Cursor}
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : StPost v C N r tx (.ready pc))
    (hc : ((prog v C N r tx).next pc σ).cursor = some c) : StPost v C N r tx c := by
  cases h with
  | q3 _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .wait2 hK
  | q4 _ hQ =>
    by_cases hlt : tx < N
    · obtain ⟨k, hk, hK⟩ := (hQ σ).1 hlt
      rw [hk] at hc; rw [cursor_emit hc]; exact .ld hlt hK
    · obtain ⟨k, hk, hK⟩ := (hQ σ).2 (Nat.le_of_not_lt hlt)
      rw [hk] at hc; rw [cursor_emit hc]; exact .sync0 hK
  | sf _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .sync0 hK
  | sr1 _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .sync1 hK
  | fin _ hQ => rw [hQ.2.2.2 σ] at hc; cases hc
  | err => rw [prog, progP_error] at hc; cases hc

/-- A pre-release group: the arrival or the first wait, or the word release alone (`tx < N`),
or the release arrival alone (`N ≤ tx`). -/
theorem stPre_fire {v C N r tx : Nat} {σ₀ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : StPre v C N r tx σ₀ (.waiting h t k)) (vs : List (Option VeriTile.Triton.MemCell)) :
    (t = [] ∧ (h = eArr r tx ∨ h = eWait1 N r tx) ∧ StPre v C N r tx σ₀ (.ready (k vs))) ∨
    (h = xRel N r tx ∧ t = [] ∧ tx < N ∧ StMid v C N r tx (.ready (k vs))) ∨
    (h = eRel r tx ∧ t = [] ∧ N ≤ tx ∧ StPost v C N r tx (.ready (k vs))) := by
  cases hs with
  | arr hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .inl ⟨rfl, .inl rfl, .q1 hS hQ⟩
  | wait1 hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .inl ⟨rfl, .inr rfl, .q2 hS hQ⟩
  | wrel hlt hK =>
    obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .inr (.inl ⟨rfl, rfl, hlt, .qa hlt hS hQ⟩)
  | rel hle hK =>
    obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .inr (.inr ⟨rfl, rfl, hle, .q3 hS hQ⟩)

/-- #2804 F21. The mid group: the release arrival alone. -/
theorem stMid_fire {v C N r tx : Nat} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : StMid v C N r tx (.waiting h t k)) (vs : List (Option VeriTile.Triton.MemCell)) :
    h = eRel r tx ∧ t = [] ∧ tx < N ∧ StPost v C N r tx (.ready (k vs)) := by
  cases hs with
  | rel hlt hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact ⟨rfl, rfl, hlt, .q3 hS hQ⟩

/-- A post-release group: one non-releasing member, and the next stage. -/
theorem stPost_fire {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {v C N r tx : Nat} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {vs : List (Option VeriTile.Triton.MemCell)}
    (hs : StPost v C N r tx (.waiting h t k)) (g : FireGroup l a s (h :: t) final vs) :
    t = [] ∧ (h = eWait2 N r tx ∨ h = eLd r tx ∨ ∃ j, h = eSync r tx j) ∧
      StPost v C N r tx (.ready (k vs)) := by
  cases hs with
  | wait2 hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact ⟨rfl, .inl rfl, .q4 hS hQ⟩
  | ld hlt hK =>
    refine ⟨rfl, .inr (.inl rfl), ?_⟩
    rw [fireGroup_load rfl rfl g]
    cases hv : MemCut.loadValue (s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩) with
    | ok w => obtain ⟨q, hq, hS, hQ⟩ := hK.1 _ w hv; rw [hq]; exact .sf hS hQ
    | error e => rw [hK.2 _ e hv]; exact .err
  | sync0 hK =>
    obtain ⟨p, hp, hc, ha, hQ⟩ := hK vs; rw [hp]; exact ⟨rfl, .inr (.inr ⟨_, rfl⟩), .sr1 (segOwn_nil hc ha) hQ⟩
  | sync1 hK =>
    obtain ⟨p, hp, hQ⟩ := hK vs
    rw [hp]; exact ⟨rfl, .inr (.inr ⟨_, rfl⟩), .fin (segOwn_fin hQ.1 hQ.2.1) hQ⟩

/-- The members other than the word release write no cell. -/
theorem member_no_write {N r tx : Nat} {x : Emission}
    (hx : x = eArr r tx ∨ x = eWait1 N r tx ∨ x = eRel r tx ∨ x = eWait2 N r tx ∨ x = eLd r tx ∨
      ∃ j, x = eSync r tx j) {k : AccessKind} {p : Addr} {m : VeriTile.Dist.Mode}
    (hm : (k, p, m) ∈ x.event.accesses) (hw : k.writes = Bool.true) : False := by
  rcases hx with rfl | rfl | rfl | rfl | rfl | ⟨j, rfl⟩
  · simp [eArr, Event.accesses, Bump.accesses, BlocksCut.counter] at hm
  · simp [eWait1, Event.accesses, BlocksCut.counter] at hm
  · simp [eRel, Event.accesses, Bump.accesses, BlocksCut.counter] at hm
  · simp [eWait2, Event.accesses, BlocksCut.counter] at hm
  · simp only [eLd, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨rfl, -, -⟩ := hm
    cases hw
  · unfold eSync SyncCut.half at hm
    split at hm <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hm

/-- The word release writes only its word. -/
theorem xRel_writes {N r tx : Nat} {k : AccessKind} {p : Addr} {m : VeriTile.Dist.Mode}
    (hm : (k, p, m) ∈ (xRel N r tx).event.accesses) : p = wordOf r tx := by
  simp only [xRel, BlocksCut.wordRelease, Event.accesses, Bump.accesses, List.mem_singleton,
    Prod.mk.injEq] at hm
  rw [hm.2.1, genK24P_word_addr]; rfl

theorem genAgent_inj {r tx r' tx' : Nat} (h : genAgent r tx = genAgent r' tx') : r = r' ∧ tx = tx' := by
  simp only [genAgent, Agent.thread.injEq, Cta.mk.injEq] at h
  exact ⟨h.1.1, h.2.2⟩

theorem wordOf_inj {r tx r' tx' : Nat} (h : wordOf r tx = wordOf r' tx') : r = r' ∧ tx = tx' := by
  simp only [wordOf, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨h.2.2, h.1⟩

/-- Every member of a group of a thread stage is no initiation, and writes only the thread's
word, as its word release. -/
theorem group_facts {v C N r tx : Nat} {σ₀ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : StPre v C N r tx σ₀ (.waiting h t k) ∨ StMid v C N r tx (.waiting h t k) ∨
      StPost v C N r tx (.waiting h t k)) :
    (∀ x ∈ h :: t, ∀ t', x.event ≠ .initiate t') ∧
    ∀ x ∈ h :: t, ∀ k p m, (k, p, m) ∈ x.event.accesses → k.writes = Bool.true →
      x = xRel N r tx ∧ p = wordOf r tx := by
  have hsync : ∀ j t', (eSync r tx j).event ≠ .initiate t' := by
    intro j t' h; unfold eSync SyncCut.half at h; split at h <;> cases h
  have single : ∀ x0 : Emission, (∀ t', x0.event ≠ .initiate t') →
      (∀ k p m, (k, p, m) ∈ x0.event.accesses → k.writes = Bool.true → False) →
      (∀ x ∈ [x0], ∀ t', x.event ≠ .initiate t') ∧
      ∀ x ∈ [x0], ∀ k p m, (k, p, m) ∈ x.event.accesses → k.writes = Bool.true →
        x = xRel N r tx ∧ p = wordOf r tx := by
    intro x0 h1 h2
    refine ⟨fun x hx => ?_, fun x hx k p m hm hw => ?_⟩ <;>
      simp only [List.mem_singleton] at hx <;> subst hx
    · exact h1
    · exact (h2 k p m hm hw).elim
  have nw : ∀ x0 : Emission, (x0 = eArr r tx ∨ x0 = eWait1 N r tx ∨ x0 = eRel r tx ∨
      x0 = eWait2 N r tx ∨ x0 = eLd r tx ∨ ∃ j, x0 = eSync r tx j) →
      ∀ k p m, (k, p, m) ∈ x0.event.accesses → k.writes = Bool.true → False :=
    fun _ hx _ _ _ hm hw => member_no_write hx hm hw
  have hx0 : (∀ x ∈ [xRel N r tx], ∀ t', x.event ≠ .initiate t') ∧
      ∀ x ∈ [xRel N r tx], ∀ k p m, (k, p, m) ∈ x.event.accesses → k.writes = Bool.true →
        x = xRel N r tx ∧ p = wordOf r tx := by
    refine ⟨fun x hx t' => ?_, fun x hx k p m hm hw => ?_⟩ <;>
      simp only [List.mem_singleton] at hx <;> subst hx
    · simp [xRel, BlocksCut.wordRelease]
    · exact ⟨rfl, xRel_writes hm⟩
  rcases hs with hs | hs | hs <;> cases hs
  all_goals first
    | exact hx0
    | exact single _ (by simp [eArr]) (nw _ (.inl rfl))
    | exact single _ (by simp [eWait1]) (nw _ (.inr (.inl rfl)))
    | exact single _ (by simp [eRel]) (nw _ (.inr (.inr (.inl rfl))))
    | exact single _ (by simp [eWait2]) (nw _ (.inr (.inr (.inr (.inl rfl)))))
    | exact single _ (by simp [eLd]) (nw _ (.inr (.inr (.inr (by exact .inr (.inl rfl))))))
    | exact single _ (hsync _) (nw _ (.inr (.inr (.inr (.inr (.inr ⟨_, rfl⟩))))))

/-- Every ready stage writes only the thread's own cells. -/
theorem ready_writes {v C N r tx : Nat} {σ₀ : DistState} {pc : Except String Cursor}
    (hs : StPre v C N r tx σ₀ (.ready pc) ∨ StMid v C N r tx (.ready pc) ∨
      StPost v C N r tx (.ready pc)) (m : DistState)
    {p : Addr} (hp : p ∈ ((prog v C N r tx).segment pc).writes m) : OwnCell v C N r tx p := by
  rcases hs with hs | hs | hs <;> cases hs
  · exact ((segOwn_start v C N r tx σ₀).1 m).2 p hp
  all_goals first
    | (rename_i hS _; exact (hS.1 m).2 p hp)
    | (simp [prog, progP, Nested.program] at hp)

/-- The run invariant of one thread (restated for #2804 F21): before its `DD:208` word release
and release arrival fire it is at a pre-release stage and, if `tx < N`, its word holds the start
value; after the word release and before the arrival it is at a mid stage; after the arrival it
is at a post-release stage and, if `tx < N`, has issued its word release. It issues its word
release at most once, and once it has, its word holds the start value plus one. -/
def ThreadInv (v C N : Nat) (σ₀ σ : DistState) (s : Config (Except String Cursor)) (r tx : Nat) :
    Prop :=
  (Occurrence.issued (genAgent r tx) (eRel r tx) ∉ s.history →
    Occurrence.issued (genAgent r tx) (xRel N r tx) ∉ s.history →
    (∀ c, s.pc (genAgent r tx) = some c → StPre v C N r tx σ₀ c) ∧
    (tx < N → s.mem.cell (wordOf r tx) = σ.cell (wordOf r tx))) ∧
  (Occurrence.issued (genAgent r tx) (eRel r tx) ∉ s.history →
    Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ s.history →
    ∀ c, s.pc (genAgent r tx) = some c → StMid v C N r tx c) ∧
  (Occurrence.issued (genAgent r tx) (eRel r tx) ∈ s.history →
    (∀ c, s.pc (genAgent r tx) = some c → StPost v C N r tx c) ∧
    (tx < N → Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ s.history)) ∧
  AtMostOnce s.history (Occurrence.issued (genAgent r tx) (xRel N r tx)) ∧
  (tx < N → Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ s.history → ∀ n : Nat,
    σ.cell (wordOf r tx) = .of .nat n →
      s.mem.cell (wordOf r tx) = .of .nat (SignalOp.add.apply n 1))

/-- The run invariant of the generated launch. -/
def K24Inv (v C N : Nat) (σ₀ σ : DistState) (s : Config (Except String Cursor)) : Prop :=
  s.pending = [] ∧ (∀ a c, s.pc a = some c → ∃ r tx, r < N ∧ tx < 128 ∧ a = genAgent r tx) ∧
  ∀ r tx, r < N → tx < 128 → ThreadInv v C N σ₀ σ s r tx

theorem thread_stage {v C N : Nat} {σ₀ σ : DistState} {s : Config (Except String Cursor)}
    {r tx : Nat} (hi : ThreadInv v C N σ₀ σ s r tx) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (hc : s.pc (genAgent r tx) = some c) :
    StPre v C N r tx σ₀ c ∨ StMid v C N r tx c ∨ StPost v C N r tx c := by
  by_cases hm : Occurrence.issued (genAgent r tx) (eRel r tx) ∈ s.history
  · exact .inr (.inr ((hi.2.2.1 hm).1 c hc))
  · by_cases hx : Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ s.history
    · exact .inr (.inl (hi.2.1 hm hx c hc))
    · exact .inl ((hi.1 hm hx).1 c hc)

theorem k24Inv_initial (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (σ : DistState) :
    K24Inv v C N σ₀ σ ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) := by
  refine ⟨rfl, fun a c h => ?_, fun r tx hr htx => ⟨fun _ _ => ⟨fun c hc => ?_, fun _ => rfl⟩,
    fun _ h => by simp [Launch.initial] at h, fun h => by simp [Launch.initial] at h,
    fun i j hi => by simp [Launch.initial] at hi, fun _ h => by simp [Launch.initial] at h⟩⟩
  · simp only [Launch.initial, Option.map_eq_some_iff] at h
    obtain ⟨pc, hpc, -⟩ := h
    exact genK24P_start_some hpc
  · simp only [Launch.initial, genK24P_start (plan128 v) env hr hN htx hσ, Option.map_some,
      Option.some.injEq] at hc
    subst hc
    exact .start

open private bumpMem from VeriTile.Dist.Exec in
/-- #2804 F21. The word release, a group of its own, stores the start value plus one into the
thread's word. -/
theorem xrel_group_cell {P : Type} {l : Launch P} {a : Agent} {s final : Machine} {N r tx : Nat}
    {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup l a s [xRel N r tx] final vs) {n : Nat}
    (hn : s.mem.cell (wordOf r tx) = .of .nat n) :
    final.mem.cell (wordOf r tx) = .of .nat (SignalOp.add.apply n 1) := by
  cases g with
  | cons _ _ _ f2 rest2 =>
    cases rest2
    unfold xRel BlocksCut.wordRelease at f2
    cases f2 with
    | bump _ _ old read =>
      have hw : BlocksCut.wordOn (barrierView N r).base 1 r tx = wordOf r tx := genK24P_word_addr N tx r
      have hr := read rfl
      simp only [Machine.count?] at hr
      rw [hw, hn] at hr
      simp [VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs] at hr
      subst hr
      simp only [bumpMem, hw]
      exact l.cells.read_same _ _ _

theorem eRel_ne_xRel (N r tx : Nat) : eRel r tx ≠ xRel N r tx := by
  simp [eRel, xRel, BlocksCut.wordRelease, BlocksCut.counter]

/-- The members other than the release group are neither the release arrival nor the word
release. -/
theorem other_ne {N r tx : Nat} {x : Emission}
    (hx : x = eArr r tx ∨ x = eWait1 N r tx ∨ x = eWait2 N r tx ∨ x = eLd r tx ∨
      ∃ j, x = eSync r tx j) : x ≠ eRel r tx ∧ x ≠ xRel N r tx := by
  rcases hx with rfl | rfl | rfl | rfl | ⟨j, rfl⟩
  · simp [eArr, eRel, xRel, BlocksCut.wordRelease, BlocksCut.counter]
  · simp [eWait1, eRel, xRel, BlocksCut.wordRelease]
  · simp [eWait2, eRel, xRel, BlocksCut.wordRelease]
  · simp [eLd, eRel, xRel, BlocksCut.wordRelease]
  · unfold eSync SyncCut.half
    split <;> simp [eRel, xRel, BlocksCut.wordRelease, BlocksCut.counter, SyncCut.phaseObject]

/-- A step that appends neither the thread's release arrival nor its word release, keeps its
word, and moves its program state within its phase, keeps the thread invariant. -/
theorem threadInv_frame {v C N : Nat} {σ₀ σ : DistState} {s t : Config (Except String Cursor)}
    {r tx : Nat} (hI : ThreadInv v C N σ₀ σ s r tx) (S : List Occurrence)
    (hh : t.history = s.history ++ S) (hS1 : Occurrence.issued (genAgent r tx) (eRel r tx) ∉ S)
    (hS2 : Occurrence.issued (genAgent r tx) (xRel N r tx) ∉ S)
    (hc : t.mem.cell (wordOf r tx) = s.mem.cell (wordOf r tx))
    (hpre : Occurrence.issued (genAgent r tx) (eRel r tx) ∉ s.history →
      Occurrence.issued (genAgent r tx) (xRel N r tx) ∉ s.history → ∀ c,
      t.pc (genAgent r tx) = some c → ∃ c0, s.pc (genAgent r tx) = some c0 ∧
        (StPre v C N r tx σ₀ c0 → StPre v C N r tx σ₀ c))
    (hmid : Occurrence.issued (genAgent r tx) (eRel r tx) ∉ s.history →
      Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ s.history → ∀ c,
      t.pc (genAgent r tx) = some c → ∃ c0, s.pc (genAgent r tx) = some c0 ∧
        (StMid v C N r tx c0 → StMid v C N r tx c))
    (hpost : Occurrence.issued (genAgent r tx) (eRel r tx) ∈ s.history → ∀ c,
      t.pc (genAgent r tx) = some c → ∃ c0, s.pc (genAgent r tx) = some c0 ∧
        (StPost v C N r tx c0 → StPost v C N r tx c)) :
    ThreadInv v C N σ₀ σ t r tx := by
  have m1 : Occurrence.issued (genAgent r tx) (eRel r tx) ∈ t.history ↔
      Occurrence.issued (genAgent r tx) (eRel r tx) ∈ s.history := by
    rw [hh, List.mem_append]; exact ⟨fun h => h.resolve_right hS1, .inl⟩
  have m2 : Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ t.history ↔
      Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ s.history := by
    rw [hh, List.mem_append]; exact ⟨fun h => h.resolve_right hS2, .inl⟩
  refine ⟨fun hn hx => ?_, fun hn hx c hc' => ?_, fun hm => ?_,
    by rw [hh]; exact atMostOnce_append hI.2.2.2.1 hS2,
    fun hlt hx n hn => hc.trans (hI.2.2.2.2 hlt (m2.1 hx) n hn)⟩
  · have hn' := mt m1.2 hn
    have hx' := mt m2.2 hx
    obtain ⟨h1, h3⟩ := hI.1 hn' hx'
    refine ⟨fun c hc' => ?_, fun hlt => hc.trans (h3 hlt)⟩
    obtain ⟨c0, e0, f0⟩ := hpre hn' hx' c hc'
    exact f0 (h1 c0 e0)
  · have hn' := mt m1.2 hn
    have hx' := m2.1 hx
    obtain ⟨c0, e0, f0⟩ := hmid hn' hx' c hc'
    exact f0 (hI.2.1 hn' hx' c0 e0)
  · have hm' := m1.1 hm
    obtain ⟨h1, h2⟩ := hI.2.2.1 hm'
    refine ⟨fun c hc' => ?_, fun hlt => m2.2 (h2 hlt)⟩
    obtain ⟨c0, e0, f0⟩ := hpost hm' c hc'
    exact f0 (h1 c0 e0)

theorem singleton_once {α : Type} {x o : α} : ∀ i j : Nat, [x][i]? = some o → [x][j]? = some o →
    i = j
  | 0, 0, _, _ => rfl
  | _ + 1, _, hi, _ => by simp at hi
  | 0, _ + 1, _, hj => by simp at hj

/-- **The run invariant is kept by every step.** -/
theorem k24Inv_step (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hcount : 128 * N < 2 ^ 31) {σ : DistState} {s t : Config (Except String Cursor)} {c : Choice}
    (hs : K24Inv v C N σ₀ σ s) (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) :
    K24Inv v C N σ₀ σ t := by
  obtain ⟨hpend, hthr, hinv⟩ := hs
  cases st with
  | segment atPC code owner access success =>
    rename_i b pc seg mem
    subst code
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hthr _ _ atPC
    have hprog := genK24P_program (C := C) (plan128 v) env σ₀ hrb htb
    have hIb := hinv rb tb hrb htb
    have hstb := thread_stage hIb atPC
    rw [hprog] at success
    have hcell : ∀ r tx, mem.cell (wordOf r tx) = s.mem.cell (wordOf r tx) := fun r tx =>
      genK24P_seg_frame v C N rb tb pc success fun hp =>
        ownCell_not_word (ready_writes hstb _ hp : OwnCell v C N rb tb ⟨.global tx, ⟨"barrier_signal"⟩, r⟩)
    refine ⟨hpend, fun a c' h => ?_, fun r tx hr htx => ?_⟩
    · by_cases hab : a = genAgent rb tb
      · subst hab; exact ⟨rb, tb, hrb, htb, rfl⟩
      · simp only [Function.update_of_ne hab] at h; exact hthr _ _ h
    · refine threadInv_frame (hinv r tx hr htx) _ rfl (by simp) (by simp) (hcell r tx) ?_ ?_ ?_
      all_goals
        intros
        rename_i c' hc'
        by_cases hab : genAgent r tx = genAgent rb tb
        · obtain ⟨rfl, rfl⟩ := genAgent_inj hab
          simp only [Function.update_self] at hc'
          rw [hprog] at hc'
          first
            | exact ⟨_, atPC, fun h0 => stPre_next v hrb htb hcount h0 hc'⟩
            | exact ⟨_, atPC, fun h0 => stMid_next h0 hc'⟩
            | exact ⟨_, atPC, fun h0 => stPost_next v h0 hc'⟩
        · simp only [Function.update_of_ne hab] at hc'
          exact ⟨c', hc', id⟩
  | fire atPC owned events =>
    rename_i b h t' k final values
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hthr _ _ atPC
    have hIb := hinv rb tb hrb htb
    obtain ⟨hni, hwr⟩ := group_facts (thread_stage hIb atPC)
    have hhist := fireGroup_history events
    refine ⟨(fireGroup_pending events hni).trans hpend, fun a c' hc => ?_, fun r tx hr htx => ?_⟩
    · by_cases hab : a = genAgent rb tb
      · subst hab; exact ⟨rb, tb, hrb, htb, rfl⟩
      · simp only [Function.update_of_ne hab] at hc; exact hthr _ _ hc
    · by_cases hab : r = rb ∧ tx = tb
      · obtain ⟨rfl, rfl⟩ := hab
        have hne' : xRel N r tx ≠ eRel r tx := Ne.symm (eRel_ne_xRel N r tx)
        by_cases hm : Occurrence.issued (genAgent r tx) (eRel r tx) ∈ s.history
        · -- after the release arrival: one non-releasing member
          obtain ⟨rfl, hh, hnext⟩ := stPost_fire ((hIb.2.2.1 hm).1 _ atPC) events
          have hne := other_ne (N := N) (.inr (.inr hh))
          refine threadInv_frame hIb _ hhist (by simp [Ne.symm hne.1]) (by simp [Ne.symm hne.2])
            (fireGroup_cell events fun x hx k p m hm hw _ => by
              simp only [List.mem_singleton] at hx; subst hx
              exact hne.2 (hwr _ List.mem_cons_self k p m hm hw).1)
            (fun hn => absurd hm hn) (fun hn => absurd hm hn) fun _ c hc => ⟨_, atPC, fun _ => ?_⟩
          simp only [Function.update_self, Option.some.injEq] at hc
          subst hc; exact hnext
        · by_cases hx : Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ s.history
          · -- the release arrival alone, after the word release
            obtain ⟨rfl, rfl, hlt, hnext⟩ := stMid_fire (hIb.2.1 hm hx _ atPC) values
            have hin : Occurrence.issued (genAgent r tx) (eRel r tx) ∈ final.history := by
              rw [hhist]; simp
            have hcl : final.mem.cell (wordOf r tx) = s.mem.cell (wordOf r tx) :=
              fireGroup_cell events fun x hx k p m hm hw _ => by
                simp only [List.mem_singleton] at hx; subst hx
                exact (member_no_write (N := N) (.inr (.inr (.inl rfl))) hm hw).elim
            refine ⟨fun hn => absurd hin hn, fun hn => absurd hin hn,
              fun _ => ⟨fun c hc => ?_, fun _ => by rw [hhist]; exact List.mem_append_left _ hx⟩,
              by rw [hhist]; exact atMostOnce_append hIb.2.2.2.1 (by simp [hne']),
              fun _ _ n hn => hcl.trans (hIb.2.2.2.2 hlt hx n hn)⟩
            simp only [Function.update_self, Option.some.injEq] at hc
            subst hc; exact hnext
          · rcases stPre_fire ((hIb.1 hm hx).1 _ atPC) values with
              ⟨rfl, hh, hnext⟩ | ⟨rfl, rfl, hlt, hnext⟩ | ⟨rfl, rfl, hle, hnext⟩
            · have hne := other_ne (N := N) (hh.elim .inl fun e => .inr (.inl e))
              refine threadInv_frame hIb _ hhist (by simp [Ne.symm hne.1]) (by simp [Ne.symm hne.2])
                (fireGroup_cell events fun x hx k p m hm hw _ => by
                  simp only [List.mem_singleton] at hx; subst hx
                  exact hne.2 (hwr _ List.mem_cons_self k p m hm hw).1)
                (fun _ _ c hc => ⟨_, atPC, fun _ => ?_⟩) (fun _ h => absurd h hx)
                fun hn => absurd hn hm
              simp only [Function.update_self, Option.some.injEq] at hc
              subst hc; exact hnext
            · -- the word release alone fires
              have hxin : Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ final.history := by
                rw [hhist]; simp
              have hrn : Occurrence.issued (genAgent r tx) (eRel r tx) ∉ final.history := by
                rw [hhist]; simp [hm, Ne.symm hne']
              refine ⟨fun _ hn => absurd hxin hn, fun _ _ c hc => ?_, fun hn => absurd hn hrn,
                by rw [hhist]; exact atMostOnce_new hx singleton_once,
                fun _ _ n hn => xrel_group_cell events (((hIb.1 hm hx).2 hlt).trans hn)⟩
              simp only [Function.update_self, Option.some.injEq] at hc
              subst hc; exact hnext
            · -- the release arrival alone fires (`N ≤ tx`, no word release)
              have hin : Occurrence.issued (genAgent r tx) (eRel r tx) ∈ final.history := by
                rw [hhist]; simp
              refine ⟨fun hn => absurd hin hn, fun hn => absurd hin hn,
                fun _ => ⟨fun c hc => ?_, fun hlt => absurd hlt (by omega)⟩,
                by rw [hhist]; exact atMostOnce_append hIb.2.2.2.1 (by simp [hne']),
                fun hlt => absurd hlt (by omega)⟩
              simp only [Function.update_self, Option.some.injEq] at hc
              subst hc; exact hnext
      · have hne : genAgent r tx ≠ genAgent rb tb := fun he => hab (genAgent_inj he)
        have hS : ∀ y, Occurrence.issued (genAgent r tx) y ∉
            List.map (Occurrence.issued (genAgent rb tb)) (h :: t') := by
          intro y hy
          simp only [List.mem_map] at hy
          obtain ⟨x, -, hx⟩ := hy
          simp only [Occurrence.issued.injEq] at hx
          exact hne hx.1.symm
        refine threadInv_frame (hinv r tx hr htx) _ hhist (hS _) (hS _)
          (fireGroup_cell events fun x hx k p m hm hw he => hab ?_) ?_ ?_ ?_
        · obtain ⟨h1, h2⟩ := wordOf_inj ((hwr x hx k p m hm hw).2.symm.trans he)
          exact ⟨h1.symm, h2.symm⟩
        all_goals
          intros
          rename_i c hc
          simp only [Function.update_of_ne hne] at hc
          exact ⟨c, hc, id⟩
  | deliver outstanding => rw [hpend] at outstanding; simp at outstanding

/-- **The run invariant.** Every state of every run of the generated launch from any state `σ`
satisfies `K24Inv`. -/
theorem genK24P_run_inv (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    K24Inv v C N σ₀ σ f := by
  suffices ∀ s, K24Inv v C N σ₀ σ s → ∀ {sched f},
      Run (genK24NLaunch (plan128 v) env σ₀ C N) s sched f → K24Inv v C N σ₀ σ f from
    this _ (k24Inv_initial v env hN hσ σ) run
  intro s hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (k24Inv_step v env hcount hs st)


/-- **Piece 3, at most one release per word.** In every run of the generated launch, at most one
occurrence writes `barrier_signal[t]` of rank `r`: every write to it is the `DD:208` word release
of thread `r` of rank `t` (`genK24P_word_writer`), which that thread issues at most once
(`genK24P_run_inv`). -/
theorem genK24P_word_once (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r t i j : Nat} {y z : Occurrence} (hi : f.history[i]? = some y) (hj : f.history[j]? = some z)
    {k k' : AccessKind} {m m' : VeriTile.Dist.Mode}
    (hy : y.access ⟨.global r, ⟨"barrier_signal"⟩, t⟩ k m) (hwy : k.writes = Bool.true)
    (hz : z.access ⟨.global r, ⟨"barrier_signal"⟩, t⟩ k' m') (hwz : k'.writes = Bool.true) :
    i = j := by
  have key : ∀ {n : Nat} {o : Occurrence} {k : AccessKind} {m : VeriTile.Dist.Mode},
      f.history[n]? = some o → o.access ⟨.global r, ⟨"barrier_signal"⟩, t⟩ k m →
      k.writes = Bool.true → t < N ∧ r < 128 ∧
        o = .issued (genAgent t r) (xRel N t r) := by
    intro n o k m hn ho hw
    have hmem := List.mem_of_getElem? hn
    obtain ⟨ht, -, x, rfl, hact, hev, hdat⟩ := genK24P_word_writer v env hN hσ hcount run hmem ho hw
    obtain ⟨r', tx', -, htx', hag, -⟩ := genK24P_run_events v env hN hσ hcount run hmem
    obtain ⟨-, rfl⟩ := genAgent_inj hag
    refine ⟨ht, htx', ?_⟩
    obtain ⟨xa, xe, xd⟩ := x
    simp only at hact hev hdat
    subst hact hev hdat
    rfl
  obtain ⟨ht, hr, rfl⟩ := key hi hy hwy
  obtain ⟨-, -, hz'⟩ := key hj hz hwz
  obtain ⟨-, -, hinv⟩ := genK24P_run_inv v env hN hσ hcount run
  exact (hinv t r ht hr).2.2.2.1 i j hi (hz' ▸ hj)

/-- **The word value over runs** (restated for #2804 F21). In every state of every run of the
generated launch from `σ`, the word `barrier_signal[t]` of rank `r` (`t < N`, `r < min N 128`)
holds its start value while its writer, thread `r` of rank `t`, has not fired its `DD:208` word
release, and its start value plus one after it has, when it starts as a counting-view cell. -/
theorem genK24P_word_value (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r t : Nat} (ht : t < N) (hr : r < N) (hr' : r < 128) :
    (Occurrence.issued (genAgent t r) (xRel N t r) ∉ f.history →
      f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩) ∧
    (Occurrence.issued (genAgent t r) (xRel N t r) ∈ f.history → ∀ n : Nat,
      σ.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
      f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (SignalOp.add.apply n 1)) := by
  obtain ⟨-, -, hinv⟩ := genK24P_run_inv v env hN hσ hcount run
  have hT := hinv t r ht hr'
  refine ⟨fun hx => ?_, fun hx => hT.2.2.2.2 hr hx⟩
  by_cases hm : Occurrence.issued (genAgent t r) (eRel t r) ∈ f.history
  · exact absurd ((hT.2.2.1 hm).2 hr) hx
  · exact (hT.1 hm hx).2 hr

/-- #2804 F21. Once a thread `tx < N` has fired its release arrival, it has fired its word
release. -/
theorem genK24P_rel_xrel (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < N) (htx' : tx < 128)
    (hm : Occurrence.issued (genAgent r tx) (eRel r tx) ∈ f.history) :
    Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ f.history := by
  obtain ⟨-, -, hinv⟩ := genK24P_run_inv v env hN hσ hcount run
  exact ((hinv r tx hr htx').2.2.1 hm).2 htx

/-- A thread stage waiting on the patched-220 load is the `ld` stage of `Stage`. -/
theorem stage_ld {v C N r tx : Nat} {σ₀ : DistState}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : StPre v C N r tx σ₀ (.waiting (eLd r tx) [] k) ∨ StMid v C N r tx (.waiting (eLd r tx) [] k) ∨
      StPost v C N r tx (.waiting (eLd r tx) [] k)) :
    Stage v C N r tx σ₀ (.waiting (eLd r tx) [] k) := by
  generalize hc : (VeriTile.Dist.Cursor.waiting (eLd r tx) [] k :
    VeriTile.Dist.Cursor (Except String Cursor)) = c at h
  rcases h with h | h | h <;> cases h <;>
    simp only [VeriTile.Dist.Cursor.waiting.injEq, reduceCtorEq] at hc
  all_goals first
    | (obtain ⟨-, -, rfl⟩ := hc; exact .ld ‹_› ‹_›)
    | (obtain ⟨he, -, -⟩ := hc
       simp [eLd, eArr, eWait1, eRel, eWait2, eSync, SyncCut.half, xRel, BlocksCut.wordRelease] at he)

/-- **The cell at the patched-220 load, over runs.** In every state of every run of the generated
launch from `σ` in which thread `tx` of rank `r` waits at its patched-220 load (the load group
then reads `barrier_signal[tx]` of rank `r` from this state's memory, `fireGroup_load`): if the
writer of that word, thread `r` of rank `tx`, has fired its `DD:208` release, the cell holds the
start value plus that one release and, under the launch premises `K24WordInitCounting` and
`K24WordInitBound`, the load succeeds and the thread continues to the finish (`SF`); if the
writer has not fired its release, the cell still holds the start value. That the writer has
fired by then is the barrier counting argument, not proved here. -/
theorem genK24P_load_cell (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < N) (htx' : tx < 128) (hr' : r < 128)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting (eLd r tx) [] k))
    (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ) :
    (Occurrence.issued (genAgent tx r) (eRel tx r) ∈ f.history → ∃ n q,
      σ.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = .of .nat n ∧
      f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = .of .nat (SignalOp.add.apply n 1) ∧
      k [some (f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩)] = .ok q ∧ SF v C N r tx q) ∧
    (Occurrence.issued (genAgent tx r) (xRel N tx r) ∉ f.history →
      f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = σ.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩) := by
  obtain ⟨-, -, hinv⟩ := genK24P_run_inv v env hN hσ hcount run
  have hst := stage_ld (thread_stage (hinv r tx hr htx') hpc)
  have hv := genK24P_word_value v env hN hσ hcount run htx hr hr'
  refine ⟨fun hm => ?_, hv.1⟩
  have hx := genK24P_rel_xrel v env hN hσ hcount run htx hr hr' hm
  obtain ⟨n, q, hn, hq, hS⟩ := genK24P_released_word_ok hst hr htx h1 h2
  refine ⟨n, q, hn, hv.2 hx n hn, ?_, hS⟩
  rw [hv.2 hx n hn]; exact hq

/-! ## Round 8: the barrier count (under the named premise `K24CounterInit`) -/

/-- An occurrence whose event bumps the rendezvous counter `BlocksCut.counter 0`. -/
def IsC0 (o : Occurrence) : Bool :=
  match o.event? with
  | some x => decide (x.2.bump?.map Bump.counter = some (BlocksCut.counter 0))
  | none => Bool.false

/-- **Launch premise (counter).** The rendezvous counter of `DD:201`/`DD:208` starts at `0`. The
generated launch takes its initial value from the environment (`env.abstractInitial`), which
the generated code does not constrain. -/
def K24CounterInit {P : Type} (l : Launch P) : Prop := l.initialCount (BlocksCut.counter 0) = 0

/-- The value of counter 0 after a history whose counter-0 bumps all add one. -/
theorem value_c0 (init : Counter → Nat) (h : List Occurrence)
    (hadd : ∀ o ∈ h, IsC0 o = Bool.true →
      ∃ a m, o.event? = some (a, .bump ⟨BlocksCut.counter 0, .add, 1, m⟩)) :
    Counter.value init (h.filterMap Occurrence.event?) (BlocksCut.counter 0) =
      init (BlocksCut.counter 0) + (h.filter IsC0).length := by
  induction h using List.reverseRecOn with
  | nil => rfl
  | append_singleton l o ih =>
    have ih' := ih (fun o' ho' => hadd o' (List.mem_append_left _ ho'))
    simp only [Counter.value, List.filterMap_append, List.foldl_append, List.filter_append,
      List.length_append] at ih' ⊢
    rw [ih']
    by_cases hc : IsC0 o = Bool.true
    · obtain ⟨a, m, he⟩ := hadd o (by simp) hc
      simp [he, hc, Event.bump?, SignalOp.apply]
      exact Nat.add_assoc _ _ _
    · have hf : [o].filter IsC0 = [] := by simp [hc]
      rw [hf]
      cases he : o.event? with
      | none => simp [he]
      | some x =>
        have hx : x.2.bump?.map Bump.counter ≠ some (BlocksCut.counter 0) := by
          simpa [IsC0, he] using hc
        cases hb : x.2.bump? with
        | none => simp [he, hb]
        | some b =>
          have hbc : b.counter ≠ BlocksCut.counter 0 := by simpa [hb] using hx
          simp [he, hb, hbc]

theorem nodup_filter_of_once {α : Type} {h : List α} {P : α → Bool}
    (hu : ∀ o ∈ h, P o = Bool.true → AtMostOnce h o) : (h.filter P).Nodup := by
  rw [List.Nodup, List.pairwise_filter, List.pairwise_iff_getElem]
  intro i j hi hj hij hPi hPj heq
  have := hu _ (List.getElem_mem hi) hPi i j (List.getElem?_eq_getElem hi)
    (by rw [List.getElem?_eq_getElem hj, heq])
  omega

/-- The arrival and the release arrival of thread `tx` of rank `r`, and its second wait. -/
def tokA (r tx : Nat) : Occurrence := .issued (genAgent r tx) (eArr r tx)
def tokR (r tx : Nat) : Occurrence := .issued (genAgent r tx) (eRel r tx)
def tokW (N r tx : Nat) : Occurrence := .issued (genAgent r tx) (eWait2 N r tx)

open Classical in
/-- **The count.** If every counter-0 bump of a history is an arrival or a release arrival of a
thread, each at most once, and one release arrival is missing, there are fewer than `2 (128 N)`
counter-0 bumps. -/
theorem count_bound {N : Nat} {h : List Occurrence}
    (h6 : ∀ o ∈ h, IsC0 o = Bool.true → ∃ r tx, r < N ∧ tx < 128 ∧ (o = tokA r tx ∨ o = tokR r tx))
    (hu : ∀ r tx, r < N → tx < 128 → AtMostOnce h (tokA r tx) ∧ AtMostOnce h (tokR r tx))
    {r' tx' : Nat} (hr' : r' < N) (htx' : tx' < 128) (hn : tokR r' tx' ∉ h) :
    (h.filter IsC0).length + 1 ≤ 2 * (128 * N) := by
  let T : Finset Occurrence := ((Finset.range N) ×ˢ (Finset.range 128)).biUnion
    fun p => {tokA p.1 p.2, tokR p.1 p.2}
  have hT : T.card ≤ 2 * (128 * N) := by
    refine (Finset.card_biUnion_le).trans ?_
    calc _ ≤ ∑ _p ∈ (Finset.range N) ×ˢ (Finset.range 128), 2 :=
          Finset.sum_le_sum fun p _ => Finset.card_le_two
      _ = 2 * (128 * N) := by simp [Finset.card_product]; ring
  have hmem : tokR r' tx' ∈ T := Finset.mem_biUnion.2 ⟨(r', tx'), by simp [hr', htx'], by simp⟩
  have hnd := nodup_filter_of_once (P := IsC0) fun o ho hc => by
    obtain ⟨r, tx, hr, htx, he | he⟩ := h6 o ho hc <;> subst he
    · exact (hu r tx hr htx).1
    · exact (hu r tx hr htx).2
  have hsub : (h.filter IsC0).toFinset ⊆ T.erase (tokR r' tx') := by
    intro o ho
    rw [List.mem_toFinset, List.mem_filter] at ho
    refine Finset.mem_erase.2 ⟨fun he => hn (he ▸ ho.1), ?_⟩
    obtain ⟨r, tx, hr, htx, he⟩ := h6 o ho.1 ho.2
    exact Finset.mem_biUnion.2 ⟨(r, tx), by simp [hr, htx], by rcases he with he | he <;> simp [he]⟩
  have := Finset.card_le_card hsub
  rw [List.toFinset_card_of_nodup hnd, Finset.card_erase_of_mem hmem] at this
  have hpos : 1 ≤ T.card := Finset.card_pos.2 ⟨_, hmem⟩
  omega

section Phases2
variable (v C N r tx : Nat)

/-- Before the arrival fires. -/
inductive StA (σ₀ : DistState) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | start : StA σ₀ (.ready (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])))
  | arr {k} : K1 v C N r tx k → StA σ₀ (.waiting (eArr r tx) [] k)

/-- After the arrival, before the release group fires. -/
inductive StB : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | q1 {q} : SegOwn v C N r tx q → Q1 v C N r tx q → StB (.ready (.ok q))
  | wait1 {k} : K2 v C N r tx k → StB (.waiting (eWait1 N r tx) [] k)
  | q2 {q} : SegOwn v C N r tx q → Q2 v C N r tx q → StB (.ready (.ok q))
  | wrel {k} : tx < N → KW v C N r tx k → StB (.waiting (xRel N r tx) [] k)
  | qa {q} : SegOwn v C N r tx q → QA v C N r tx q → StB (.ready (.ok q))
  | rel {k} : K2' v C N r tx k → StB (.waiting (eRel r tx) [] k)

/-- After the release group, before the second wait fires. -/
inductive StM : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | q3 {q} : SegOwn v C N r tx q → Q3 v C N r tx q → StM (.ready (.ok q))
  | wait2 {k} : K3 v C N r tx k → StM (.waiting (eWait2 N r tx) [] k)

end Phases2

theorem stA_next (v : Nat) {C N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hcount : 128 * N < 2 ^ 31) {σ₀ σ : DistState} {pc : Except String Cursor}
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : StA v C N r tx σ₀ (.ready pc))
    (hc : ((prog v C N r tx).next pc σ).cursor = some c) : StA v C N r tx σ₀ c := by
  cases h with
  | start =>
    obtain ⟨k, hk, hK⟩ := genK24P_K1 v hr htx hcount σ₀ σ
    rw [hk] at hc; rw [cursor_emit hc]; exact .arr hK

theorem stB_next {v C N r tx : Nat} {σ : DistState} {pc : Except String Cursor}
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : StB v C N r tx (.ready pc))
    (hc : ((prog v C N r tx).next pc σ).cursor = some c) : StB v C N r tx c := by
  cases h with
  | q1 _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .wait1 hK
  | q2 _ hQ =>
    by_cases hlt : tx < N
    · obtain ⟨k, hk, hK⟩ := (q2_next hQ σ).1 hlt
      rw [hk] at hc; rw [cursor_emit hc]; exact .wrel hlt hK
    · obtain ⟨k, hk, hK⟩ := (q2_next hQ σ).2 (Nat.le_of_not_lt hlt)
      rw [hk] at hc; rw [cursor_emit hc]; exact .rel hK
  | qa _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .rel hK

theorem stM_next {v C N r tx : Nat} {σ : DistState} {pc : Except String Cursor}
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : StM v C N r tx (.ready pc))
    (hc : ((prog v C N r tx).next pc σ).cursor = some c) : StM v C N r tx c := by
  cases h with
  | q3 _ hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .wait2 hK

theorem stA_fire {v C N r tx : Nat} {σ₀ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : StA v C N r tx σ₀ (.waiting h t k)) (vs : List (Option VeriTile.Triton.MemCell)) :
    h = eArr r tx ∧ t = [] ∧ StB v C N r tx (.ready (k vs)) := by
  cases hs with
  | arr hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact ⟨rfl, rfl, .q1 hS hQ⟩

theorem stB_fire {v C N r tx : Nat} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : StB v C N r tx (.waiting h t k)) (vs : List (Option VeriTile.Triton.MemCell)) :
    (h = eWait1 N r tx ∧ t = [] ∧ StB v C N r tx (.ready (k vs))) ∨
    (h = xRel N r tx ∧ t = [] ∧ StB v C N r tx (.ready (k vs))) ∨
    (h = eRel r tx ∧ t = [] ∧ StM v C N r tx (.ready (k vs))) := by
  cases hs with
  | wait1 hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .inl ⟨rfl, rfl, .q2 hS hQ⟩
  | wrel _ hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .inr (.inl ⟨rfl, rfl, .qa hS hQ⟩)
  | rel hK => obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .inr (.inr ⟨rfl, rfl, .q3 hS hQ⟩)

theorem stM_fire {v C N r tx : Nat} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : StM v C N r tx (.waiting h t k)) : h = eWait2 N r tx ∧ t = [] := by
  cases hs with
  | wait2 _ => exact ⟨rfl, rfl⟩

/-- The early stages do not wait at the patched-220 load. -/
theorem early_not_ld {v C N r tx : Nat} {σ₀ : DistState}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : StA v C N r tx σ₀ (.waiting (eLd r tx) [] k) ∨ StB v C N r tx (.waiting (eLd r tx) [] k) ∨
      StM v C N r tx (.waiting (eLd r tx) [] k)) : False := by
  generalize hc : (VeriTile.Dist.Cursor.waiting (eLd r tx) [] k :
    VeriTile.Dist.Cursor (Except String Cursor)) = c at h
  rcases h with h | h | h <;> cases h <;>
    simp only [VeriTile.Dist.Cursor.waiting.injEq, reduceCtorEq] at hc
  all_goals (obtain ⟨he, -, -⟩ := hc; simp [eLd, eArr, eWait1, eRel, eWait2, xRel,
    BlocksCut.wordRelease] at he)

/-- Every member of a group of a thread stage is one of the seven generated emissions. -/
theorem group_members {v C N r tx : Nat} {σ₀ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : StPre v C N r tx σ₀ (.waiting h t k) ∨ StMid v C N r tx (.waiting h t k) ∨
      StPost v C N r tx (.waiting h t k)) :
    ∀ x ∈ h :: t, x = eArr r tx ∨ x = eWait1 N r tx ∨ x = eRel r tx ∨ x = xRel N r tx ∨
      x = eWait2 N r tx ∨ x = eLd r tx ∨ ∃ j, x = eSync r tx j := by
  intro x hx
  rcases hs with hs | hs | hs <;> cases hs <;>
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  all_goals (subst hx; simp)

/-- Of the seven, only the arrival and the release arrival bump counter 0. -/
theorem isC0_members {a : Agent} {N r tx : Nat} {x : Emission}
    (hx : x = eArr r tx ∨ x = eWait1 N r tx ∨ x = eRel r tx ∨ x = xRel N r tx ∨
      x = eWait2 N r tx ∨ x = eLd r tx ∨ ∃ j, x = eSync r tx j)
    (hc : IsC0 (.issued a x) = Bool.true) : x = eArr r tx ∨ x = eRel r tx := by
  rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | ⟨j, rfl⟩
  · exact .inl rfl
  · simp [IsC0, Occurrence.event?, eWait1, Event.bump?] at hc
  · exact .inr rfl
  · simp [IsC0, Occurrence.event?, xRel, BlocksCut.wordRelease, Event.bump?, BlocksCut.counter] at hc
  · simp [IsC0, Occurrence.event?, eWait2, Event.bump?] at hc
  · simp [IsC0, Occurrence.event?, eLd, Event.bump?] at hc
  · unfold eSync SyncCut.half at hc
    split at hc <;> simp [IsC0, Occurrence.event?, Event.bump?, SyncCut.phaseObject,
      BlocksCut.counter] at hc

/-- The barrier invariant of one thread, by phase: before its arrival it is at `StA` and has
issued neither its release arrival nor its second wait; after its arrival it issued it once and,
before its release, is at `StB`; after its release it issued it once and, before its second
wait, is at `StM`; once it issued its second wait, every thread has issued its release. -/
def PInv (v C N : Nat) (σ₀ : DistState) (s : Config (Except String Cursor)) (r tx : Nat) : Prop :=
  (tokA r tx ∉ s.history → (∀ c, s.pc (genAgent r tx) = some c → StA v C N r tx σ₀ c) ∧
    tokR r tx ∉ s.history ∧ tokW N r tx ∉ s.history) ∧
  (tokA r tx ∈ s.history → AtMostOnce s.history (tokA r tx) ∧ (tokR r tx ∉ s.history →
    (∀ c, s.pc (genAgent r tx) = some c → StB v C N r tx c) ∧ tokW N r tx ∉ s.history)) ∧
  (tokR r tx ∈ s.history → AtMostOnce s.history (tokR r tx) ∧ (tokW N r tx ∉ s.history →
    ∀ c, s.pc (genAgent r tx) = some c → StM v C N r tx c)) ∧
  (tokW N r tx ∈ s.history → ∀ r' tx', r' < N → tx' < 128 → tokR r' tx' ∈ s.history)

/-- The barrier invariant of the generated launch. -/
def CInv (v C N : Nat) (σ₀ : DistState) (s : Config (Except String Cursor)) : Prop :=
  (∀ a t i, Occurrence.delivered a t i ∉ s.history) ∧
  (∀ o ∈ s.history, IsC0 o = Bool.true → ∃ r tx, r < N ∧ tx < 128 ∧ (o = tokA r tx ∨ o = tokR r tx)) ∧
  ∀ r tx, r < N → tx < 128 → PInv v C N σ₀ s r tx

theorem pInv_frame {v C N : Nat} {σ₀ : DistState} {s t : Config (Except String Cursor)}
    {r tx : Nat} (hI : PInv v C N σ₀ s r tx) (S : List Occurrence)
    (hh : t.history = s.history ++ S) (hA : tokA r tx ∉ S) (hR : tokR r tx ∉ S)
    (hW : tokW N r tx ∈ S → tokW N r tx ∈ s.history)
    (hpA : tokA r tx ∉ s.history → ∀ c, t.pc (genAgent r tx) = some c →
      ∃ c0, s.pc (genAgent r tx) = some c0 ∧ (StA v C N r tx σ₀ c0 → StA v C N r tx σ₀ c))
    (hpB : tokA r tx ∈ s.history → tokR r tx ∉ s.history → ∀ c, t.pc (genAgent r tx) = some c →
      ∃ c0, s.pc (genAgent r tx) = some c0 ∧ (StB v C N r tx c0 → StB v C N r tx c))
    (hpM : tokR r tx ∈ s.history → tokW N r tx ∉ s.history → ∀ c, t.pc (genAgent r tx) = some c →
      ∃ c0, s.pc (genAgent r tx) = some c0 ∧ (StM v C N r tx c0 → StM v C N r tx c)) :
    PInv v C N σ₀ t r tx := by
  have mem : ∀ o, o ∉ S → (o ∈ t.history ↔ o ∈ s.history) := fun o ho => by
    rw [hh, List.mem_append]; exact ⟨fun h => h.resolve_right ho, .inl⟩
  have mA := mem _ hA
  have mR := mem _ hR
  have mW : tokW N r tx ∈ t.history ↔ tokW N r tx ∈ s.history := by
    rw [hh, List.mem_append]; exact ⟨fun h => h.elim id hW, .inl⟩
  obtain ⟨h1, h2, h3, h4⟩ := hI
  refine ⟨fun hn => ?_, fun hm => ?_, fun hm => ?_, fun hm r' tx' hr' htx' => ?_⟩
  · have hn' := mt mA.2 hn
    obtain ⟨a1, a2, a3⟩ := h1 hn'
    refine ⟨fun c hc => ?_, mt mR.1 a2, mt mW.1 a3⟩
    obtain ⟨c0, e0, f0⟩ := hpA hn' c hc
    exact f0 (a1 c0 e0)
  · have hm' := mA.1 hm
    obtain ⟨a1, a2⟩ := h2 hm'
    refine ⟨by rw [hh]; exact atMostOnce_append a1 hA, fun hn => ?_⟩
    have hn' := mt mR.2 hn
    obtain ⟨b1, b2⟩ := a2 hn'
    refine ⟨fun c hc => ?_, mt mW.1 b2⟩
    obtain ⟨c0, e0, f0⟩ := hpB hm' hn' c hc
    exact f0 (b1 c0 e0)
  · have hm' := mR.1 hm
    obtain ⟨a1, a2⟩ := h3 hm'
    refine ⟨by rw [hh]; exact atMostOnce_append a1 hR, fun hn c hc => ?_⟩
    have hn' := mt mW.2 hn
    obtain ⟨c0, e0, f0⟩ := hpM hm' hn' c hc
    exact f0 (a2 hn' c0 e0)
  · rw [hh]; exact List.mem_append_left _ (h4 (mW.1 hm) r' tx' hr' htx')

theorem cInv_initial (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (σ : DistState) :
    CInv v C N σ₀ ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) := by
  refine ⟨fun a t i h => by simp [Launch.initial] at h, fun o ho => by simp [Launch.initial] at ho,
    fun r tx hr htx => ⟨fun _ => ⟨fun c hc => ?_, by simp [Launch.initial], by simp [Launch.initial]⟩,
      fun h => by simp [Launch.initial] at h, fun h => by simp [Launch.initial] at h,
      fun h => by simp [Launch.initial] at h⟩⟩
  simp only [Launch.initial, genK24P_start (plan128 v) env hr hN htx hσ, Option.map_some,
    Option.some.injEq] at hc
  subst hc
  exact .start

theorem post_ne_arr {N r tx : Nat} {h : Emission}
    (hh : h = eWait2 N r tx ∨ h = eLd r tx ∨ ∃ j, h = eSync r tx j) : h ≠ eArr r tx := by
  rcases hh with rfl | rfl | ⟨j, rfl⟩
  · simp [eWait2, eArr]
  · simp [eLd, eArr]
  · unfold eSync SyncCut.half
    split <;> simp [eArr, BlocksCut.counter, SyncCut.phaseObject]

/-- **The count at the second wait.** The second wait of a thread fires only once every thread
has issued its release arrival: counter 0 starts at `0` (`K24CounterInit`), every counter-0 bump
is an arrival or a release arrival, each issued at most once, so a missing release arrival
leaves the count below `2 (128 N)`. -/
theorem wait2_all_released {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {N r tx : Nat} {vs : List (Option VeriTile.Triton.MemCell)} (hinit : K24CounterInit l)
    (g : FireGroup l a s [eWait2 N r tx] final vs)
    (h6 : ∀ o ∈ s.history, IsC0 o = Bool.true →
      ∃ r tx, r < N ∧ tx < 128 ∧ (o = tokA r tx ∨ o = tokR r tx))
    (hu : ∀ r tx, r < N → tx < 128 → AtMostOnce s.history (tokA r tx) ∧
      AtMostOnce s.history (tokR r tx)) :
    ∀ r' tx', r' < N → tx' < 128 → tokR r' tx' ∈ s.history := by
  intro r' tx' hr' htx'
  by_contra hn
  have hb := count_bound h6 hu hr' htx' hn
  have hv := value_c0 l.initialCount s.history fun o ho hc => by
    obtain ⟨r, tx, -, -, he | he⟩ := h6 o ho hc <;> subst he <;> exact ⟨_, _, rfl⟩
  have hc0 : s.count? l.initialCount (BlocksCut.counter 0) =
      some (Counter.value l.initialCount (s.history.filterMap Occurrence.event?)
        (BlocksCut.counter 0)) := rfl
  cases g with
  | cons _ _ _ f1 _ =>
    unfold eWait2 at f1
    cases f1 with
    | wait _ _ _ _ _ old read enabled =>
      rw [hc0, hv, hinit, Option.some.injEq] at read
      subst read
      simp only [Cmp.holds] at enabled
      omega

theorem cInv_step (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hcount : 128 * N < 2 ^ 31) (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N))
    {σ : DistState} {s t : Config (Except String Cursor)} {c : Choice}
    (hK : K24Inv v C N σ₀ σ s) (hs : CInv v C N σ₀ s)
    (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) : CInv v C N σ₀ t := by
  obtain ⟨hpend, hthr, hinv⟩ := hK
  obtain ⟨hdel, h6, hp⟩ := hs
  have hu : ∀ r tx, r < N → tx < 128 → AtMostOnce s.history (tokA r tx) ∧
      AtMostOnce s.history (tokR r tx) := by
    intro r tx hr htx
    have hP := hp r tx hr htx
    refine ⟨?_, ?_⟩
    · by_cases hm : tokA r tx ∈ s.history
      · exact (hP.2.1 hm).1
      · exact fun i _ hi => absurd (List.mem_of_getElem? hi) hm
    · by_cases hm : tokR r tx ∈ s.history
      · exact (hP.2.2.1 hm).1
      · exact fun i _ hi => absurd (List.mem_of_getElem? hi) hm
  cases st with
  | segment atPC code owner access success =>
    rename_i b pc seg mem
    subst code
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hthr _ _ atPC
    have hprog := genK24P_program (C := C) (plan128 v) env σ₀ hrb htb
    refine ⟨fun a t i h => ?_, fun o ho hc => ?_, fun r tx hr htx => ?_⟩
    · simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at h
      exact hdel a t i h
    · simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact h6 o ho hc
      · simp [IsC0, Occurrence.event?] at hc
    · refine pInv_frame (hp r tx hr htx) _ rfl (by simp [tokA]) (by simp [tokR]) (by simp [tokW])
        ?_ ?_ ?_
      all_goals
        intros
        rename_i c' hc'
        by_cases hab : genAgent r tx = genAgent rb tb
        · obtain ⟨rfl, rfl⟩ := genAgent_inj hab
          simp only [Function.update_self] at hc'
          rw [hprog] at hc'
          first
            | exact ⟨_, atPC, fun h0 => stA_next v hrb htb hcount h0 hc'⟩
            | exact ⟨_, atPC, fun h0 => stB_next h0 hc'⟩
            | exact ⟨_, atPC, fun h0 => stM_next h0 hc'⟩
        · simp only [Function.update_of_ne hab] at hc'
          exact ⟨c', hc', id⟩
  | fire atPC owned events =>
    rename_i b h t' k final values
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hthr _ _ atPC
    have hIb := hinv rb tb hrb htb
    have hmem := group_members (thread_stage hIb atPC)
    have hhist := fireGroup_history events
    refine ⟨fun a t i hd => ?_, fun o ho hc => ?_, fun r tx hr htx => ?_⟩
    · change Occurrence.delivered a t i ∈ final.history at hd
      rw [hhist] at hd
      simp only [List.mem_append, List.mem_map] at hd
      rcases hd with hd | ⟨x, -, hx⟩
      · exact hdel a t i hd
      · cases hx
    · change o ∈ final.history at ho
      rw [hhist] at ho
      simp only [List.mem_append, List.mem_map] at ho
      rcases ho with ho | ⟨x, hx, rfl⟩
      · exact h6 o ho hc
      · rcases isC0_members (hmem x hx) hc with rfl | rfl
        · exact ⟨rb, tb, hrb, htb, .inl rfl⟩
        · exact ⟨rb, tb, hrb, htb, .inr rfl⟩
    · by_cases hab : r = rb ∧ tx = tb
      · obtain ⟨rfl, rfl⟩ := hab
        have hP := hp r tx hr htx
        by_cases hA : tokA r tx ∈ s.history
        · by_cases hR : tokR r tx ∈ s.history
          · by_cases hW : tokW N r tx ∈ s.history
            · -- after the second wait
              have hR' : Occurrence.issued (genAgent r tx) (eRel r tx) ∈ s.history := hR
              obtain ⟨rfl, hh, -⟩ := stPost_fire ((hIb.2.2.1 hR').1 _ atPC) events
              have hne := other_ne (N := N) (.inr (.inr hh))
              have hneA := post_ne_arr hh
              exact pInv_frame hP _ hhist (by simp [tokA, Ne.symm hneA])
                (by simp [tokR, Ne.symm hne.1]) (fun _ => hW) (fun h => absurd hA h)
                (fun _ h => absurd hR h) (fun _ h => absurd hW h)
            · -- the second wait fires
              obtain ⟨rfl, rfl⟩ := stM_fire ((hP.2.2.1 hR).2 hW _ atPC)
              have hall := wait2_all_released hinit events h6 hu
              have hh' : final.history = s.history ++ [tokW N r tx] := hhist
              refine ⟨fun hn => absurd (by change _ ∈ final.history; rw [hh']; simp [hA]) hn,
                fun _ => ⟨?_, fun hn => absurd (by change _ ∈ final.history; rw [hh']; simp [hR]) hn⟩,
                fun _ => ⟨?_, fun hn => absurd (by change _ ∈ final.history; rw [hh']; simp) hn⟩,
                fun _ r' tx' hr' htx' => by
                  change _ ∈ final.history; rw [hh']; exact List.mem_append_left _ (hall r' tx' hr' htx')⟩
              · change AtMostOnce final.history _; rw [hh']
                exact atMostOnce_append (hP.2.1 hA).1 (by simp [tokA, tokW, eArr, eWait2])
              · change AtMostOnce final.history _; rw [hh']
                exact atMostOnce_append (hP.2.2.1 hR).1 (by simp [tokR, tokW, eRel, eWait2])
          · rcases stB_fire (((hP.2.1 hA).2 hR).1 _ atPC) values with ⟨rfl, rfl, hnext⟩ |
              ⟨rfl, rfl, hnext⟩ | ⟨rfl, rfl, hnext⟩
            · refine pInv_frame hP _ hhist (by simp [tokA, eArr, eWait1])
                (by simp [tokR, eRel, eWait1]) (fun hw => ?_) (fun h => absurd hA h)
                (fun _ _ c hc => ⟨_, atPC, fun _ => ?_⟩) (fun h => absurd h hR)
              · simp [tokW, eWait1, eWait2] at hw; omega
              · simp only [Function.update_self, Option.some.injEq] at hc; subst hc; exact hnext
            · -- the word release alone fires (#2804 F21)
              refine pInv_frame hP _ hhist
                (by simp [tokA, eArr, xRel, BlocksCut.wordRelease, BlocksCut.counter])
                (by simp [tokR, eRel, xRel, BlocksCut.wordRelease, BlocksCut.counter])
                (fun hw => ?_) (fun h => absurd hA h)
                (fun _ _ c hc => ⟨_, atPC, fun _ => ?_⟩) (fun h => absurd h hR)
              · simp [tokW, xRel, eWait2, BlocksCut.wordRelease] at hw
              · simp only [Function.update_self, Option.some.injEq] at hc; subst hc; exact hnext
            · -- the release arrival alone fires
              have hW0 := ((hP.2.1 hA).2 hR).2
              have hS : final.history = s.history ++ [tokR r tx] := hhist
              refine ⟨fun hn => absurd (by change _ ∈ final.history; rw [hS]; exact List.mem_append_left _ hA) hn,
                fun _ => ⟨?_, fun hn => absurd (by change _ ∈ final.history; rw [hS]; simp) hn⟩,
                fun _ => ⟨?_, fun _ c hc => ?_⟩, fun hm => ?_⟩
              · change AtMostOnce final.history _; rw [hS]
                exact atMostOnce_append (hP.2.1 hA).1 (by simp [tokA, tokR, eArr, eRel, BlocksCut.counter])
              · change AtMostOnce final.history _; rw [hS]
                exact atMostOnce_new hR singleton_once
              · simp only [Function.update_self, Option.some.injEq] at hc; subst hc; exact hnext
              · change tokW N r tx ∈ final.history at hm
                rw [hS, List.mem_append] at hm
                exact (hm.elim (fun h => hW0 h) (fun h => by simp [tokW, tokR, eWait2, eRel] at h)).elim
        · -- the arrival fires
          obtain ⟨hpcA, hR0, hW0⟩ := hP.1 hA
          obtain ⟨rfl, rfl, hnext⟩ := stA_fire (hpcA _ atPC) values
          have hS : final.history = s.history ++ [tokA r tx] := hhist
          have k1 : ∀ i : Nat, [tokA r tx][i]? = some (tokA r tx) → i = 0 := fun i hi => by
            cases i with
            | zero => rfl
            | succ i => simp at hi
          refine ⟨fun hn => absurd (by change _ ∈ final.history; rw [hS]; simp) hn,
            fun _ => ⟨?_, fun _ => ⟨fun c hc => ?_, ?_⟩⟩, fun hm => absurd ?_ hR0,
            fun hm => absurd ?_ hW0⟩
          · change AtMostOnce final.history _; rw [hS]
            exact atMostOnce_new hA fun i j hi hj => by rw [k1 i hi, k1 j hj]
          · simp only [Function.update_self, Option.some.injEq] at hc; subst hc; exact hnext
          · change tokW N r tx ∉ final.history; rw [hS, List.mem_append, not_or]
            exact ⟨hW0, by simp [tokW, tokA, eArr, eWait2]⟩
          · change tokR r tx ∈ final.history at hm; rw [hS] at hm
            simpa [tokR, tokA, eArr, eRel, BlocksCut.counter] using hm
          · change tokW N r tx ∈ final.history at hm; rw [hS] at hm
            simpa [tokW, tokA, eArr, eWait2] using hm
      · have hne : genAgent r tx ≠ genAgent rb tb := fun he => hab (genAgent_inj he)
        have hS : ∀ y, Occurrence.issued (genAgent r tx) y ∉
            List.map (Occurrence.issued (genAgent rb tb)) (h :: t') := by
          intro y hy
          simp only [List.mem_map] at hy
          obtain ⟨x, -, hx⟩ := hy
          simp only [Occurrence.issued.injEq] at hx
          exact hne hx.1.symm
        refine pInv_frame (hp r tx hr htx) _ hhist (hS _) (hS _) (fun h => absurd h (hS _)) ?_ ?_ ?_
        all_goals
          intros
          rename_i c hc
          simp only [Function.update_of_ne hne] at hc
          exact ⟨c, hc, id⟩
  | deliver outstanding => rw [hpend] at outstanding; simp at outstanding

/-- **The barrier invariant over runs** (under `K24CounterInit`). -/
theorem genK24P_run_cinv (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N)) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    CInv v C N σ₀ f := by
  suffices ∀ s, K24Inv v C N σ₀ σ s → CInv v C N σ₀ s → ∀ {sched f},
      Run (genK24NLaunch (plan128 v) env σ₀ C N) s sched f → CInv v C N σ₀ f from
    this _ (k24Inv_initial v env hN hσ σ) (cInv_initial v env hN hσ σ) run
  intro s hK hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (k24Inv_step v env hcount hK st) (cInv_step v env hcount hinit hK hs st)

/-- **The writer has released by the load** (under `K24CounterInit`). In every state of every run
in which thread `tx` of rank `r` waits at its patched-220 load, the writer of the word it loads,
thread `r` of rank `tx`, has fired its `DD:208` release. -/
theorem genK24P_writer_released (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N)) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < N) (htx' : tx < 128) (hr' : r < 128)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting (eLd r tx) [] k)) :
    Occurrence.issued (genAgent tx r) (eRel tx r) ∈ f.history := by
  obtain ⟨-, -, hp⟩ := genK24P_run_cinv v env hN hσ hcount hinit run
  have hP := hp r tx hr htx'
  have hW : tokW N r tx ∈ f.history := by
    by_contra hW
    by_cases hA : tokA r tx ∈ f.history
    · by_cases hR : tokR r tx ∈ f.history
      · exact early_not_ld (σ₀ := σ₀) (.inr (.inr ((hP.2.2.1 hR).2 hW _ hpc)))
      · exact early_not_ld (σ₀ := σ₀) (.inr (.inl (((hP.2.1 hA).2 hR).1 _ hpc)))
    · exact early_not_ld (σ₀ := σ₀) (.inl ((hP.1 hA).1 _ hpc))
  exact hP.2.2.2 hW tx r htx hr'

/-- **Piece 3, the load value** (under `K24CounterInit`, `K24WordInitCounting` and
`K24WordInitBound`). In every state of every run in which thread `tx` of rank `r` waits at its
patched-220 load, `barrier_signal[tx]` of rank `r` holds its start value plus the one release
into it, and the load succeeds and continues to the finish. Without `K24CounterInit` the cell
holds the start value or the start value plus that release (`genK24P_load_cell`). -/
theorem genK24P_load_ok (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N)) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < N) (htx' : tx < 128) (hr' : r < 128)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting (eLd r tx) [] k))
    (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ) :
    ∃ n q, σ.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = .of .nat n ∧
      f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = .of .nat (SignalOp.add.apply n 1) ∧
      k [some (f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩)] = .ok q ∧ SF v C N r tx q :=
  (genK24P_load_cell v env hN hσ hcount run hr htx htx' hr' hpc h1 h2).1
    (genK24P_writer_released v env hN hσ hcount hinit run hr htx htx' hr' hpc)

/-! ## Round 9: the per-thread map onto `repairedK24Launch`, and the `SoundLaunch` fields -/

/-- The `DD:208` release arrival of every generated thread is the event of the hand model's
`.barrierArrive` step (the same counter, `notifyBarrierCounter`, and mode); only the actor
differs (thread `tx` of CTA `0` of rank `r` for the hand CTA agent of rank `r`). -/
theorem eRel_hand_event (r tx : Nat) :
    (eRel r tx).event = .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ := rfl

/-- The hand model's `.barrierArrive` step emits that event and continues at `.barrierWait`. -/
theorem hand_barrierArrive (N : Nat) (v : NotifyVariant) (rr : Fin N) (r tx : Nat) :
    k24Next N v Bool.false rr .barrierArrive =
      .emitGroup ⟨notifyAgent rr, (eRel r tx).event, .noValue⟩ [] (fun _ => .barrierWait) := rfl

open Classical in
/-- **The hand image of one generated thread.** Thread `tx` of rank `r` is at the hand model's
`.zeroCtrl` phase before its `DD:208` release group is ready, at `.barrierArrive` while that
group waits, at `.barrierWait` from the release to its finish (the `DD:208` return, the
patched-220 load and patched 221 fold into the hand wait, A5(a) granularity), and done when it
has no cursor. -/
noncomputable def handPC (N : Nat) (s : Config (Except String Cursor)) (r tx : Nat) :
    Option K24PC :=
  if s.pc (genAgent r tx) = none then none
  else if tokR r tx ∈ s.history then some .barrierWait
  else if ∃ k, s.pc (genAgent r tx) = some (.waiting (eRel r tx) [] k) then
    some .barrierArrive
  else some (.zeroCtrl 0 ⟨0, by decide⟩)

/-- **The per-thread map, in every state of every run** (no counter premise). The hand image of
each generated thread is read off its stage: `.zeroCtrl` and `.barrierArrive` are the
pre-release stages `StPre` (`.barrierArrive` exactly the waiting release group), `.barrierWait`
the post-release stages `StPost`, and `none` a thread with no cursor. -/
theorem genK24P_handPC (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) :
    (handPC N f r tx = none ↔ f.pc (genAgent r tx) = none) ∧
    (handPC N f r tx = some (.zeroCtrl 0 ⟨0, by decide⟩) → ∃ c, f.pc (genAgent r tx) = some c ∧
      (StPre v C N r tx σ₀ c ∨ StMid v C N r tx c) ∧ tokR r tx ∉ f.history) ∧
    (handPC N f r tx = some .barrierArrive → ∃ k,
      f.pc (genAgent r tx) = some (.waiting (eRel r tx) [] k) ∧
      (StPre v C N r tx σ₀ (.waiting (eRel r tx) [] k) ∨ StMid v C N r tx (.waiting (eRel r tx) [] k)) ∧
      tokR r tx ∉ f.history) ∧
    (handPC N f r tx = some .barrierWait → ∃ c, f.pc (genAgent r tx) = some c ∧
      StPost v C N r tx c ∧ tokR r tx ∈ f.history) := by
  obtain ⟨-, -, hinv⟩ := genK24P_run_inv v env hN hσ hcount run
  have hT := hinv r tx hr htx
  refine ⟨⟨fun h => ?_, fun h => ?_⟩, fun h => ?_, fun h => ?_, fun h => ?_⟩
  · unfold handPC at h
    split_ifs at h with h1
    exact h1
  · unfold handPC; rw [if_pos h]
  · unfold handPC at h
    split_ifs at h with h1 h2 h3 <;> simp at h
    obtain ⟨c, hc⟩ := Option.ne_none_iff_exists'.mp h1
    refine ⟨c, hc, ?_, h2⟩
    by_cases hx : Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ f.history
    · exact .inr (hT.2.1 h2 hx c hc)
    · exact .inl ((hT.1 h2 hx).1 c hc)
  · unfold handPC at h
    split_ifs at h with h1 h2 h3 <;> simp at h
    obtain ⟨k, hk⟩ := h3
    refine ⟨k, hk, ?_, h2⟩
    by_cases hx : Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ f.history
    · exact .inr (hT.2.1 h2 hx _ hk)
    · exact .inl ((hT.1 h2 hx).1 _ hk)
  · unfold handPC at h
    split_ifs at h with h1 h2 <;> simp at h
    obtain ⟨c, hc⟩ := Option.ne_none_iff_exists'.mp h1
    exact ⟨c, hc, (hT.2.2.1 h2).1 c hc, h2⟩

/-- **The hand wait, folded** (under `K24CounterInit`). Once a generated thread has fired its
`DD:208` return, every thread of every rank has fired its `DD:208` release, so every hand rank
agent has made its `.barrierArrive` step: the hand threshold `1 * N` is reached. -/
theorem genK24P_hand_wait (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N)) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hW : tokW N r tx ∈ f.history) :
    ∀ r' tx', r' < N → tx' < 128 → tokR r' tx' ∈ f.history ∧ handPC N f r' tx' ≠
      some (.zeroCtrl 0 ⟨0, by decide⟩) ∧ handPC N f r' tx' ≠ some .barrierArrive := by
  obtain ⟨-, -, hp⟩ := genK24P_run_cinv v env hN hσ hcount hinit run
  intro r' tx' hr' htx'
  have hP : PInv v C N σ₀ f r tx := hp r tx hr htx
  unfold PInv at hP
  have hR := hP.2.2.2 hW r' tx' hr' htx'
  have hm := genK24P_handPC v env hN hσ hcount run hr' htx'
  refine ⟨hR, fun h => ?_, fun h => ?_⟩
  · obtain ⟨c, -, -, hn⟩ := hm.2.1 h; exact hn hR
  · obtain ⟨c, -, -, hn⟩ := hm.2.2.1 h; exact hn hR

/-- **The load without `K24CounterInit`** (under `K24WordInitCounting`, `K24WordInitBound` and
`N ≤ 128`). In every state of every run in which thread `tx` of rank `r` waits at its
patched-220 load, the cell holds the start value or the start value plus the one release into
it, and in both cases the load succeeds and the thread continues to patched 221 and the finish.
`N ≤ 128` is needed because the writer of word `tx` of rank `r` is thread `r` of rank `tx`: a
rank `r ≥ 128` has no such thread. -/
theorem genK24P_load_any (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hN128 : N ≤ 128) {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < N)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting (eLd r tx) [] k))
    (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ) :
    ∃ n q, σ.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = .of .nat n ∧
      (f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = .of .nat n ∨
        f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = .of .nat (SignalOp.add.apply n 1)) ∧
      k [some (f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩)] = .ok q ∧ SF v C N r tx q := by
  have htx' : tx < 128 := Nat.lt_of_lt_of_le htx hN128
  have hr' : r < 128 := Nat.lt_of_lt_of_le hr hN128
  obtain ⟨-, -, hinv⟩ := genK24P_run_inv v env hN hσ hcount run
  have hst := stage_ld (thread_stage (hinv r tx hr htx') hpc)
  have hv := genK24P_word_value v env hN hσ hcount run htx hr hr'
  obtain ⟨n, hn⟩ := h1 r tx hr htx
  have hb := h2 r tx n hr htx hn
  have h3 : (2 : Nat) ^ 32 - 1 + 1 = 2 ^ 32 := by norm_num
  by_cases hm : Occurrence.issued (genAgent tx r) (xRel N tx r) ∈ f.history
  · have hc := hv.2 hm n hn
    obtain ⟨q, hq, hS⟩ := genK24P_ld_word_ok hst (n := SignalOp.add.apply n 1)
      (by simp only [SignalOp.apply]; omega)
    exact ⟨n, q, hn, .inr hc, by rw [hc]; exact hq, hS⟩
  · have hc : f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = .of .nat n := (hv.1 hm).trans hn
    obtain ⟨q, hq, hS⟩ := genK24P_ld_word_ok hst (n := n) (by omega)
    exact ⟨n, q, hn, .inl hc, by rw [hc]; exact hq, hS⟩

/-! ### `SoundLaunch` fields -/

/-- The other half of `groups` holds on every reachable group: each member's actor is the
thread that emits it. -/
theorem genK24P_groups_within (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {a : Agent}
    {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : PCReach (genK24NLaunch (plan128 v) env σ₀ C N) a (.waiting h t k)) :
    ∀ x ∈ h :: t, x.actor.within a := by
  intro x hx
  obtain ⟨r, tx, -, -, rfl, hact, -⟩ := genK24P_group_events v env hN hσ hcount hpc hx
  rw [hact]; rfl

/-- **`SoundLaunch.groups` at reachable program states** (#2804 F21, UNSIGNED). Every group a
thread of the generated launch emits at a reachable program state is a singleton, hence a
`CASGroup`, and its member's actor is the emitting thread. Under F21 the `DD:208` word release
and the release arrival are separate groups (`q2_next`), which refutes the round-13
`genK24P_groups_refuted`/`genK24P_not_soundLaunch`; both are removed. `SoundLaunch.groups`
quantifies over every program state; unreachable ones are not covered here. -/
theorem genK24P_groups_reach (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {a : Agent}
    {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : PCReach (genK24NLaunch (plan128 v) env σ₀ C N) a (.waiting h t k)) :
    t = [] ∧ CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  have ht : t = [] := by
    obtain ⟨pc, hst⟩ := pcReach_started hpc
    obtain ⟨r, tx, hr, htx, rfl⟩ := genK24P_start_some hst
    cases genK24P_stage v env hr hN htx hσ hcount hpc <;> rfl
  subst ht
  exact ⟨rfl, .inl rfl, genK24P_groups_within v env hN hσ hcount hpc⟩

theorem within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- Every occurrence of a run is on the source path of its own owner. -/
theorem genK24P_program_owner (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {o : Occurrence} (ho : o ∈ f.history) {a : Agent} (ha : o.program? = some a) : a = o.owner := by
  cases o with
  | segment b rd wr =>
    simp only [Occurrence.program?, Option.some.injEq] at ha
    exact ha.symm
  | issued b x =>
    simp only [Occurrence.program?, Option.some.injEq] at ha
    subst ha
    obtain ⟨r, tx, -, -, h1, h2, -⟩ := genK24P_run_events v env hN hσ hcount run ho
    simp only [Occurrence.owner]
    rw [h1, h2]
  | delivered => simp [Occurrence.program?] at ha

/-- **`SoundLaunch.nestedPath`** for the generated launch. -/
theorem genK24P_nestedPath (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) :
    ∀ s sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f run x hx y hy a h1 h2
  have e1 := genK24P_program_owner v env hN hσ hcount run hx h1
  have e2 := genK24P_program_owner v env hN hσ hcount run hy h2
  rw [← e1, ← e2]
  exact .inl (within_self a)

/-- **`SoundLaunch.uniqueThreadPath`** for the generated launch. -/
theorem genK24P_uniqueThreadPath (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) :
    ∀ s sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f run x hx y hy c g t hxo hyo a b h1 h2
  rw [genK24P_program_owner v env hN hσ hcount run hx h1,
    genK24P_program_owner v env hN hσ hcount run hy h2, hxo, hyo]

/-- **Launch premise (grid).** The environment gives every rank a one-dimensional grid; the
generated launch takes `gridRank` from it. -/
def K24GridRank (env : Dist.Launch Unit) (N : Nat) : Prop := ∀ r, r < N → env.gridRank r = 1

/-- **`SoundLaunch.pidLength`** for the generated launch, under `K24GridRank`. -/
theorem genK24P_pidLength (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) {C N : Nat}
    (hg : K24GridRank env N) :
    ∀ a c, ((genK24NLaunch (plan128 v) env σ₀ C N).start a).isSome → a.cta? = some c →
      c.pid.length = (genK24NLaunch (plan128 v) env σ₀ C N).gridRank c.rank := by
  intro a c hs hc
  obtain ⟨pc, hpc⟩ := Option.isSome_iff_exists.mp hs
  obtain ⟨r, tx, hr, -, rfl⟩ := genK24P_start_some hpc
  simp only [genAgent, Agent.cta?, Option.some.injEq] at hc
  subst hc
  exact (hg r hr).symm


/-- **The frame, the three kinds of written cells** (owner list 80 item 6, option (a); UNSIGNED,
the hand frame is unchanged). In every run of the generated launch every write goes to
one of: (1) a `barrier_signal` word (the `DD:208` word release); (2) a cell of one of the four
channel control tensors `channel_start_offset`, `channel_end_offset`, `channel_head_idx`,
`channel_tail_idx` of the writer's own rank (the `DD:203`–`DD:206` clears); (3) a thread-local
cell of the writer (`barrier_acq`, a pending result). Case (1) allows any `barrier_signal` word
of any rank; `genK24P_word_writer` names the exact word (`barrier_signal[r]` of rank `tx`) and its
only writer (the `DD:208` release of thread `tx` of rank `r`). -/
theorem genK24P_frame_three (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {z : Occurrence} (hz : z ∈ f.history) {p : Addr} {kind : AccessKind}
    {m : VeriTile.Dist.Mode} (hacc : z.access p kind m) (hw : kind.writes = Bool.true) :
    (∃ r t, p = ⟨.global r, ⟨"barrier_signal"⟩, t⟩) ∨
    (∃ r tx, r < N ∧ tx < 128 ∧ z.owner = genAgent r tx ∧ p.space = .global r ∧
      (p.region = ⟨"channel_start_offset"⟩ ∨ p.region = ⟨"channel_end_offset"⟩ ∨
        p.region = ⟨"channel_head_idx"⟩ ∨ p.region = ⟨"channel_tail_idx"⟩)) ∨
    (∃ r tx, r < N ∧ tx < 128 ∧ z.owner = genAgent r tx ∧ p.space = .local ⟨r, [0]⟩ tx) := by
  rcases genK24P_frame v env hN hσ hcount run hz hacc hw with h | ⟨r, tx, hr, htx, how, hc | hl⟩
  · exact .inl h
  · obtain ⟨region, hreg, hs, hreg', -⟩ := clearedBy_addr hc
    refine .inr (.inl ⟨r, tx, hr, htx, how, hs, ?_⟩)
    simp only [ctrlRegions, List.mem_cons, List.not_mem_nil, or_false] at hreg
    rcases hreg with rfl | rfl | rfl | rfl
    exacts [.inl hreg', .inr (.inl hreg'), .inr (.inr (.inl hreg')), .inr (.inr (.inr hreg'))]
  · exact .inr (.inr ⟨r, tx, hr, htx, how, hl⟩)

/-- A cursor whose next step is a group has a segment that runs (toward `¬ Fault` and
`Completes`: the ready stages before a group never get stuck in their segment). -/
theorem seg_some_of_emit {v C N r tx : Nat} {q : Cursor} {σ : DistState} {h : Emission}
    {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hn : (prog v C N r tx).next (.ok q) σ = .emitGroup h t k) :
    ∃ m, ((prog v C N r tx).segment (.ok q)).run σ = some m := by
  have hf : ({ q.frame (.single default) with memory := σ } : Expr.Frame) = q.frame σ := rfl
  simp only [prog, progP, Nested.program, Fx.segment, Walk.fx, hf] at hn ⊢
  cases hw : (Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
      (genLibP (plan128 v) C N r tx)).run (q.frame σ) with
  | error e =>
    simp only [bind, Except.bind] at hn
    rw [hw] at hn
    simp [Except.toOption] at hn
  | ok fr => exact ⟨_, rfl⟩


/-- **The ready stages run** (toward `¬ Fault`). At every ready stage of a generated thread other
than the last one (`FinS`), the segment runs from every state. The error stage is excluded by
the type of `h`; under `K24WordInitCounting` and `K24WordInitBound` no run reaches it
(`genK24P_load_any`). -/
theorem stage_ready_runs (v : Nat) {C N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hcount : 128 * N < 2 ^ 31) {σ₀ σ : DistState} {q : Cursor}
    (h : Stage v C N r tx σ₀ (.ready (.ok q))) :
    (∃ m, ((prog v C N r tx).segment (.ok q)).run σ = some m) ∨ FinS v C N r tx q := by
  generalize hc : (VeriTile.Dist.Cursor.ready (Except.ok q) :
    VeriTile.Dist.Cursor (Except String Cursor)) = c at h
  cases h with
  | start =>
    cases hc
    obtain ⟨k, hk, -⟩ := genK24P_K1 v hr htx hcount σ₀ σ
    exact .inl (seg_some_of_emit hk)
  | q1 _ hQ => cases hc; obtain ⟨k, hk, -⟩ := hQ σ; exact .inl (seg_some_of_emit hk)
  | q2 _ hQ =>
    cases hc
    by_cases hlt : tx < N
    · obtain ⟨k, hk, -⟩ := (q2_next hQ σ).1 hlt; exact .inl (seg_some_of_emit hk)
    · obtain ⟨k, hk, -⟩ := (q2_next hQ σ).2 (Nat.le_of_not_lt hlt); exact .inl (seg_some_of_emit hk)
  | qa _ hQ => cases hc; obtain ⟨k, hk, -⟩ := hQ σ; exact .inl (seg_some_of_emit hk)
  | q3 _ hQ => cases hc; obtain ⟨k, hk, -⟩ := hQ σ; exact .inl (seg_some_of_emit hk)
  | q4 _ hQ =>
    cases hc
    by_cases hlt : tx < N
    · obtain ⟨k, hk, -⟩ := (hQ σ).1 hlt; exact .inl (seg_some_of_emit hk)
    · obtain ⟨k, hk, -⟩ := (hQ σ).2 (Nat.le_of_not_lt hlt); exact .inl (seg_some_of_emit hk)
  | sf _ hQ => cases hc; obtain ⟨k, hk, -⟩ := hQ σ; exact .inl (seg_some_of_emit hk)
  | sr1 _ hQ => cases hc; obtain ⟨k, hk, -⟩ := hQ σ; exact .inl (seg_some_of_emit hk)
  | fin _ hQ => cases hc; exact .inr hQ
  | _ => cases hc

/-! ## Round 10: the last segment, every wait fires or blocks, and `¬ Fault` over runs -/

/-- **The last stage's segment runs** (`FinS`): it writes nothing back and leaves memory as it is. -/
theorem fin_seg_run {v C N r tx : Nat} {q : Cursor} (h : FinS v C N r tx q) (σ : DistState) :
    ((prog v C N r tx).segment (.ok q)).run σ = some σ := by
  obtain ⟨ht, hp, hterm, -⟩ := h
  have hc : q.code = [] := by simp [Cursor.code, ht]
  have hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.false := by rw [hc]; rfl
  have hw : Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q
      (genLibP (plan128 v) C N r tx) = Nested.flat (genArgsP C N r tx).worker
      (genArgsP C N r tx).signalRegion q (genLibP (plan128 v) C N r tx) := by
    simp [Nested.walk, hn]
  have hl : q.localPrefix = .ok [] := by simp [Cursor.localPrefix, hc, Macro.anyNestedList]
  simp [prog, progP, Nested.program, hw, Nested.flat, Walk.fx, Fx.segment, Cursor.checkedEffect,
    Cursor.effect, hl, hp, LocalWord.writeback, stmtsFx, Fx.seq, Fx.ok, Fx.cond, Cursor.cutAfter,
    hterm, Cursor.rest, ht, Cursor.frame]
  exact ⟨_, rfl, rfl⟩

/-- **Every ready stage runs** its segment, the last one included. -/
theorem stage_ready_run (v : Nat) {C N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hcount : 128 * N < 2 ^ 31) {σ₀ σ : DistState} {q : Cursor}
    (h : Stage v C N r tx σ₀ (.ready (.ok q))) :
    ∃ m, ((prog v C N r tx).segment (.ok q)).run σ = some m := by
  rcases stage_ready_runs v hr htx hcount (σ := σ) h with h | h
  · exact h
  · exact ⟨σ, fin_seg_run h σ⟩

/-- A ready stage carries `SegOwn`. -/
theorem stage_segOwn {v C N r tx : Nat} {σ₀ : DistState} {q : Cursor}
    (h : Stage v C N r tx σ₀ (.ready (.ok q))) : SegOwn v C N r tx q := by
  generalize hc : (VeriTile.Dist.Cursor.ready (Except.ok q) :
    VeriTile.Dist.Cursor (Except String Cursor)) = c at h
  cases h with
  | start => cases hc; exact segOwn_start v C N r tx σ₀
  | q1 hS _ => cases hc; exact hS
  | q2 hS _ => cases hc; exact hS
  | qa hS _ => cases hc; exact hS
  | q3 hS _ => cases hc; exact hS
  | q4 hS _ => cases hc; exact hS
  | sf hS _ => cases hc; exact hS
  | sr1 hS _ => cases hc; exact hS
  | fin hS _ => cases hc; exact hS
  | _ => cases hc

/-- A thread's own cell is accessible to it (its rank's control tensors, its local cells). -/
theorem ownCell_accessible {v C N r tx : Nat} {p : Addr} (symm : VeriTile.Triton.RegionName → Bool)
    (h : OwnCell v C N r tx p) : AccessibleAt symm (genAgent r tx) p := by
  rcases h with h | h
  · obtain ⟨-, -, hs, -, -⟩ := clearedBy_addr h
    obtain ⟨sp, reg, off⟩ := p
    simp only at hs; subst hs
    simp [AccessibleAt, Accessible, genAgent, Agent.rankOf]
  · obtain ⟨sp, reg, off⟩ := p
    simp only at h; subst h
    simp [AccessibleAt, Accessible, genAgent]

/-- A trace with no initiation has no cell in flight. -/
theorem not_inFlight_noInit {tr : Trace} (h : ∀ x ∈ tr, ∀ t, x.2 ≠ .initiate t) (p : Addr) :
    ¬ InFlight tr p := by
  rintro ⟨t, ht, -⟩
  have hpos : 0 < tr.countP (fun x => x.2 = .initiate t) := by unfold Transfer.pending at ht; omega
  obtain ⟨x, hx, hxe⟩ := List.countP_pos_iff.1 hpos
  exact h x hx t (by simpa using hxe)

/-- No trace of a run of the generated launch has an initiation. -/
theorem genK24P_noInit (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t := by
  intro x hx t hxt
  simp only [Machine.trace, List.mem_filterMap] at hx
  obtain ⟨o, ho, he⟩ := hx
  cases o with
  | segment => simp [Occurrence.event?] at he
  | issued a e =>
    simp only [Occurrence.event?, Option.some.injEq] at he
    subst he
    obtain ⟨-, -, -, -, -, -, hg⟩ := genK24P_run_events v env hN hσ hcount run ho
    exact genEvent_not_initiate hg t hxt
  | delivered a t' i => exact (genK24P_run_no_delivery v env hN hσ hcount run).2 _ _ _ ho

theorem not_pendingFence_nil {s : Machine} (h : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  simp [PendingFence, PendingArrival, h]

/-- **The segment step.** In every run, a generated thread at a ready stage other than the error
state can run its segment. -/
theorem genK24P_seg_step (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) {q : Cursor}
    (hpc : f.pc (genAgent r tx) = some (.ready (.ok q))) :
    ∃ u, step (genK24NLaunch (plan128 v) env σ₀ C N) f (.agent (genAgent r tx)) u := by
  have hst := genK24P_stage v env hr hN htx hσ hcount ((run_reach run).1 _ _ hpc)
  have hprog : (genK24NLaunch (plan128 v) env σ₀ C N).program (genAgent r tx) = prog v C N r tx :=
    genK24P_program _ env σ₀ hr htx
  obtain ⟨m, hm⟩ := stage_ready_run v hr htx hcount (σ := f.mem) hst
  have hown := (stage_segOwn hst).1 f.mem
  have hfree := not_inFlight_noInit (genK24P_noInit v env hN hσ hcount run)
  refine ⟨_, .segment (mem := m) hpc rfl ?_ ?_ ?_⟩
  · rw [hprog]
    simp only [prog, progP, Nested.program, Fx.segment]
    exact genWorkerP_agent C N r tx
  · intro p hp
    rw [hprog] at hp
    refine ⟨ownCell_accessible (v := v) (C := C) (N := N) _ ?_, hfree p⟩
    rcases hp with hp | hp
    · exact hown.1 p hp
    · exact hown.2 p hp
  · rw [hprog]; exact hm

/-- A single bump on a counter other than a memory word fires. -/
theorem single_bump_fires {P : Type} {l : Launch P} {a : Agent} {s : Machine} {x : Emission}
    {b : Bump} (hx : x.event = .bump b) (hd : x.data = .noValue) (hc : ∀ p, b.counter ≠ .word p)
    (hpend : s.pending = []) : ∃ final vs, FireGroup l a s [x] final vs := by
  obtain ⟨act, ev, dat⟩ := x
  simp only at hx hd; subst hx hd
  have hacc : ∀ k p m, (k, p, m) ∉ (Event.bump b).accesses := by
    intro k p m hm
    cases hcb : b.counter with
    | word p' => exact hc p' hcb
    | _ => simp [Event.accesses, Bump.accesses, hcb] at hm
  have hread : s.count? l.initialCount b.counter =
      some (Counter.value l.initialCount s.trace b.counter) := by
    cases hcb : b.counter with
    | word p => exact absurd hcb (hc p)
    | _ => rfl
  exact ⟨_, _, .cons (fun k p m hm => (hacc k p m hm).elim) (fun k p m hm => (hacc k p m hm).elim)
    (not_pendingFence_nil hpend _) (Fire.bump act b _ fun _ => hread) (.nil _)⟩

/-- **A wait fires or is blocked.** A single wait on a counter other than a memory word either
fires or is a `BlockedGroup`. -/
theorem single_wait {P : Type} {l : Launch P} {a : Agent} {s : Machine} {x : Emission}
    {c : Counter} {cmp : Cmp} {n : Nat} {m : VeriTile.Dist.Mode} (hx : x.event = .wait c cmp n m)
    (hd : x.data = .noValue) (hc : ∀ p, c ≠ .word p) (hpend : s.pending = []) :
    (∃ final vs, FireGroup l a s [x] final vs) ∨ BlockedGroup l a s [x] := by
  obtain ⟨act, ev, dat⟩ := x
  simp only at hx hd; subst hx hd
  have hacc : ∀ k p m', (k, p, m') ∉ (Event.wait c cmp n m).accesses := by
    intro k p m' hm
    cases c with
    | word p' => exact hc p' rfl
    | _ => simp [Event.accesses] at hm
  have hread : s.count? l.initialCount c = some (Counter.value l.initialCount s.trace c) := by
    cases c with
    | word p' => exact absurd rfl (hc p')
    | _ => rfl
  by_cases hh : cmp.holds (Counter.value l.initialCount s.trace c) n
  · exact .inl ⟨_, _, .cons (fun k p m' h => (hacc k p m' h).elim)
      (fun k p m' h => (hacc k p m' h).elim) (not_pendingFence_nil hpend _)
      (Fire.wait act c cmp n m _ hread hh) (.nil _)⟩
  · exact .inr ⟨[], ⟨act, .wait c cmp n m, .noValue⟩, [], s, [], rfl, .nil _,
      fun k p m' h => (hacc k p m' h).elim, fun k p m' h => (hacc k p m' h).elim,
      .inr ⟨c, cmp, n, m, _, rfl, rfl, hread, hh⟩⟩

/-- A single load of an accessible cell that is not in flight fires. -/
theorem single_load {P : Type} {l : Launch P} {a : Agent} {s : Machine} {x : Emission}
    {p : Addr} {m : VeriTile.Dist.Mode} (hx : x.event = .access .load p m) (hd : x.data = .noValue)
    (hacc : AccessibleAt l.symm x.actor p) (hfree : ¬ InFlight s.trace p) (hpend : s.pending = []) :
    ∃ final vs, FireGroup l a s [x] final vs := by
  obtain ⟨act, ev, dat⟩ := x
  simp only at hx hd hacc; subst hx hd
  refine ⟨_, _, .cons (fun k p' m' h => ?_) (fun k p' m' h => ?_) (not_pendingFence_nil hpend _)
    (Fire.load act p m) (.nil _)⟩
  · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at h
    obtain ⟨-, rfl, -⟩ := h; exact hacc
  · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at h
    obtain ⟨-, rfl, -⟩ := h; exact hfree

/-- **Launch premise (new, tier B).** `barrier_signal` is on the symmetric heap of the
environment, so the `DD:208` word release of thread `tx` of rank `r` into rank `tx ≠ r` is
accessible. -/
def K24SignalSymm (env : Dist.Launch Unit) : Prop := env.symm ⟨"barrier_signal"⟩ = Bool.true

/-- **The release arrival fires** (restated for #2804 F21: the `DD:208` arrival is a group of
its own). -/
theorem rel_fires {P : Type} {l : Launch P} {s : Machine} {r tx : Nat} (hpend : s.pending = []) :
    ∃ final vs, FireGroup l (genAgent r tx) s [eRel r tx] final vs :=
  single_bump_fires rfl rfl (fun p h => by cases h) hpend

/-- **The word release fires** (#2804 F21: a group of its own). With the word holding a natural
number and `barrier_signal` on the symmetric heap (the premise `hsym`, which is stronger than the
word being accessible: the word on the thread's own rank is accessible without it), the DL-140 word
release fires. -/
theorem xrel_fires {P : Type} {l : Launch P} {s : Machine} {N r tx : Nat}
    (hpend : s.pending = []) (hfree : ∀ x ∈ s.trace, ∀ t, x.2 ≠ .initiate t)
    (hsym : l.symm ⟨"barrier_signal"⟩ = Bool.true)
    (hn : ∃ n : Nat, s.mem.cell (wordOf r tx) = .of .nat n) :
    ∃ final vs, FireGroup l (genAgent r tx) s [xRel N r tx] final vs := by
  obtain ⟨n, hn⟩ := hn
  have hw : BlocksCut.wordOn (barrierView N r).base 1 r tx = wordOf r tx := genK24P_word_addr N tx r
  refine ⟨_, _, .cons (fun k p m h => ?_) (fun k p m h => ?_) (not_pendingFence_nil hpend _)
    (Fire.bump (genAgent r tx) _ n fun _ => ?_) (.nil _)⟩
  · simp only [xRel, BlocksCut.wordRelease, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at h
    obtain ⟨-, rfl, -⟩ := h
    rw [hw]
    exact ⟨accessible_global _ _, .inr hsym⟩
  · simp only [xRel, BlocksCut.wordRelease, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at h
    obtain ⟨-, rfl, -⟩ := h
    exact not_inFlight_noInit hfree _
  · simp only [Machine.count?]
    rw [hw]
    change (s.mem.cell (wordOf r tx)).readAs .nat = some n
    rw [hn]; simp [VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs]

theorem run_snoc {P : Type} {l : Launch P} {s t u : Config P} {xs : Schedule} {c : Choice}
    (r : Run l s xs t) (st : step l t c u) : Run l s (xs ++ [c]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons st' _ ih => exact .cons st' (ih st)

/-- Induction over a run, with the run up to each step available. -/
theorem run_prefix_ind {P : Type} {l : Launch P} {s0 : Config P} (Q : Config P → Prop)
    (h0 : Q s0) (hs : ∀ pre s c t, Run l s0 pre s → Q s → step l s c t → Q t) {sched : Schedule}
    {f : Config P} (run : Run l s0 sched f) : Q f := by
  suffices ∀ pre s, Run l s0 pre s → Q s → ∀ {sched f}, Run l s sched f → Q f from
    this [] s0 (.nil _) h0 run
  intro pre s hpre hQ sched f run
  induction run generalizing pre with
  | nil => exact hQ
  | cons st _ ih => exact ih (pre ++ [_]) (run_snoc hpre st) (hs _ _ _ _ hpre hQ st)

/-- **No run reaches the error state** under pieces 1 and 2: the patched-220 load always
continues (`genK24P_load_any`), and no other step produces an error cursor. -/
theorem genK24P_no_err (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) (a : Agent) (e : String) :
    f.pc a ≠ some (.ready (.error e)) := by
  refine run_prefix_ind (Q := fun s => ∀ a e, s.pc a ≠ some (.ready (.error e))) ?_ ?_ run a e
  · intro a e h
    simp only [Launch.initial, Option.map_eq_some_iff] at h
    obtain ⟨pc, hst, hpc⟩ := h
    obtain ⟨r, tx, hr, htx, rfl⟩ := genK24P_start_some hst
    rw [(genK24P_thread_run_fill v env hr hN htx hσ hcount).1] at hst
    cases hst; cases hpc
  · intro pre s c t hpre hQ st a e
    cases st with
    | segment atPC code owner access success =>
      rename_i b pc seg mem
      by_cases hab : a = b
      · subst hab
        simp only [Function.update_self]
        cases ((genK24NLaunch (plan128 v) env σ₀ C N).program a).next pc s.mem <;>
          simp [Next.cursor]
      · simp only [Function.update_of_ne hab]; exact hQ a e
    | fire atPC owned events =>
      rename_i b h t' k final values
      by_cases hab : a = b
      · subst hab
        simp only [Function.update_self, ne_eq, Option.some.injEq,
          VeriTile.Dist.Cursor.ready.injEq]
        obtain ⟨-, hag, hinv⟩ := genK24P_run_inv v env hN hσ hcount hpre
        obtain ⟨r, tx, hr, htx, rfl⟩ := hag _ _ atPC
        rcases thread_stage (hinv r tx hr htx) atPC with hs | hs | hs
        · cases hs with
          | arr hK => obtain ⟨p, hp, -⟩ := hK values; rw [hp]; simp
          | wait1 hK => obtain ⟨p, hp, -⟩ := hK values; rw [hp]; simp
          | wrel _ hK => obtain ⟨p, hp, -⟩ := hK values; rw [hp]; simp
          | rel _ hK => obtain ⟨p, hp, -⟩ := hK values; rw [hp]; simp
        · cases hs with
          | rel _ hK => obtain ⟨p, hp, -⟩ := hK values; rw [hp]; simp
        · cases hs with
          | wait2 hK => obtain ⟨p, hp, -⟩ := hK values; rw [hp]; simp
          | ld hlt hK =>
            rw [fireGroup_load rfl rfl events]
            obtain ⟨n, q, -, -, hq, -⟩ :=
              genK24P_load_any v env hN hσ hcount hN128 hpre hr hlt atPC h1 h2
            rw [hq]; simp
          | sync0 hK => obtain ⟨p, hp, -⟩ := hK values; rw [hp]; simp
          | sync1 hK => obtain ⟨p, hp, -⟩ := hK values; rw [hp]; simp
      · simp only [Function.update_of_ne hab]; exact hQ a e
    | deliver => exact hQ a e

/-- **Every wait fires or is blocked** (and every other group fires). In every run, a generated
thread waiting on a group either fires it or the group is a `BlockedGroup`. The word release
needs the word to hold a natural number (`K24WordInitCounting`) and, into another rank, the
new named premise `K24SignalSymm`. Only the two barrier waits and the patched-221 return can
block. -/
theorem genK24P_wait_fires_or_blocked (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N : Nat} (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (hsym : K24SignalSymm env)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting h t k)) :
    (∃ final vs, FireGroup (genK24NLaunch (plan128 v) env σ₀ C N) (genAgent r tx) f.toMachine
        (h :: t) final vs) ∨
      BlockedGroup (genK24NLaunch (plan128 v) env σ₀ C N) (genAgent r tx) f.toMachine (h :: t) := by
  obtain ⟨hpend, -, hinv⟩ := genK24P_run_inv v env hN hσ hcount run
  have hfree := genK24P_noInit v env hN hσ hcount run
  have hc0 : ∀ p, BlocksCut.counter 0 ≠ .word p := by intro p h; cases h
  have hph : ∀ p, SyncCut.phaseObject ⟨r, [0]⟩ 128 ≠ .word p := by
    intro p h; simp [SyncCut.phaseObject] at h
  by_cases hm : Occurrence.issued (genAgent r tx) (eRel r tx) ∈ f.history
  · cases ((hinv r tx hr htx).2.2.1 hm).1 _ hpc with
    | wait2 _ => exact single_wait rfl rfl hc0 hpend
    | ld hlt _ =>
      refine .inl (single_load rfl rfl ?_ (not_inFlight_noInit hfree _) hpend)
      simp [AccessibleAt, Accessible, eLd, genAgent, Agent.rankOf]
    | sync0 _ =>
      exact .inl (single_bump_fires (b := ⟨SyncCut.phaseObject ⟨r, [0]⟩ 128, .add, 1,
        .atomic .cta .release⟩) (by simp [eSync, SyncCut.half]) rfl hph hpend)
    | sync1 _ =>
      exact single_wait (c := SyncCut.phaseObject ⟨r, [0]⟩ 128) (cmp := .ge) (n := 128)
        (m := .atomic .cta .acquire) (by simp [eSync, SyncCut.half]) rfl hph hpend
  · by_cases hx : Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ f.history
    · cases (hinv r tx hr htx).2.1 hm hx _ hpc with
      | rel _ _ => exact .inl (rel_fires hpend)
    · obtain ⟨hs, hw⟩ := (hinv r tx hr htx).1 hm hx
      cases hs _ hpc with
      | arr _ => exact .inl (single_bump_fires rfl rfl hc0 hpend)
      | wait1 _ => exact single_wait rfl rfl hc0 hpend
      | wrel hlt _ =>
        obtain ⟨n, hn⟩ := h1 tx r hlt hr
        exact .inl (xrel_fires hpend hfree hsym ⟨n, (hw hlt).trans hn⟩)
      | rel _ _ => exact .inl (rel_fires hpend)

/-- **`¬ Fault` over runs.** No state of any run of the generated launch is a fault, under pieces 1
and 2 (`K24WordInitCounting`, `K24WordInitBound`), the new named premise `K24SignalSymm`, and
`N ≤ 128` (taken from `genK24P_load_any`). `K24CounterInit` is not needed. -/
theorem genK24P_not_fault (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (hsym : K24SignalSymm env) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    ¬ Fault (genK24NLaunch (plan128 v) env σ₀ C N) f := by
  rintro (⟨a, c, hpc, hns, hm⟩ | ⟨o, ho, -⟩)
  · obtain ⟨-, hag, -⟩ := genK24P_run_inv v env hN hσ hcount run
    obtain ⟨r, tx, hr, htx, rfl⟩ := hag _ _ hpc
    cases c with
    | ready pc =>
      cases pc with
      | error e => exact genK24P_no_err v env hN hσ hcount hN128 h1 h2 run _ e hpc
      | ok q => exact hns (genK24P_seg_step v env hN hσ hcount run hr htx hpc)
    | waiting h t k =>
      have hown := genK24P_groups_within v env hN hσ hcount ((run_reach run).1 _ _ hpc)
      rcases genK24P_wait_fires_or_blocked v env hN hσ hcount h1 hsym run hr htx hpc with
        ⟨final, vs, g⟩ | hb
      · exact hns ⟨_, .fire hpc hown g⟩
      · exact hm ⟨hown, hb⟩
  · rw [(genK24P_run_no_delivery v env hN hσ hcount run).1] at ho
    cases ho

/-! ## Round 10: a progress measure and a completing schedule -/

/-- The depth of the `DD:208` release arrival: after the word release and its empty segment for
`tx < N` (#2804 F21). -/
def rd (N tx : Nat) : Nat := if tx < N then 7 else 5

/-- The depth of the patched-221 arrival: after the word release, the load and its write-back
for `tx < N`. -/
def sd (N tx : Nat) : Nat := if tx < N then 13 else 9

section StagesE
variable (v C N r tx : Nat)

/-- **The stages with their depth**: the number of the thread's own steps before it. -/
inductive StageE (σ₀ : DistState) : VeriTile.Dist.Cursor (Except String Cursor) → Nat → Prop
  | start : StageE σ₀ (.ready (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) []))) 0
  | arr {k} : K1 v C N r tx k → StageE σ₀ (.waiting (eArr r tx) [] k) 1
  | q1 {q} : SegOwn v C N r tx q → Q1 v C N r tx q → StageE σ₀ (.ready (.ok q)) 2
  | wait1 {k} : K2 v C N r tx k → StageE σ₀ (.waiting (eWait1 N r tx) [] k) 3
  | q2 {q} : SegOwn v C N r tx q → Q2 v C N r tx q → StageE σ₀ (.ready (.ok q)) 4
  | wrel {k} : tx < N → KW v C N r tx k → StageE σ₀ (.waiting (xRel N r tx) [] k) 5
  | qa {q} : tx < N → SegOwn v C N r tx q → QA v C N r tx q → StageE σ₀ (.ready (.ok q)) 6
  | rel {k} : K2' v C N r tx k → StageE σ₀ (.waiting (eRel r tx) [] k) (rd N tx)
  | q3 {q} : SegOwn v C N r tx q → Q3 v C N r tx q → StageE σ₀ (.ready (.ok q)) (rd N tx + 1)
  | wait2 {k} : K3 v C N r tx k → StageE σ₀ (.waiting (eWait2 N r tx) [] k) (rd N tx + 2)
  | q4 {q} : SegOwn v C N r tx q → Q4 v C N r tx q → StageE σ₀ (.ready (.ok q)) (rd N tx + 3)
  | ld {k} : tx < N → LdK v C N r tx k → StageE σ₀ (.waiting (eLd r tx) [] k) (rd N tx + 4)
  | sf {q} : tx < N → SegOwn v C N r tx q → SF v C N r tx q →
      StageE σ₀ (.ready (.ok q)) (rd N tx + 5)
  | sync0 {k} : SyncRest (plan128 v) C N r tx 0 k →
      StageE σ₀ (.waiting (eSync r tx (2 * 0)) [] k) (sd N tx)
  | sr1 {q} : SegOwn v C N r tx q → SR1 v C N r tx q → StageE σ₀ (.ready (.ok q)) (sd N tx + 1)
  | sync1 {k} : SR2 v C N r tx k → StageE σ₀ (.waiting (eSync r tx (2 * 0 + 1)) [] k) (sd N tx + 2)
  | fin {q} : SegOwn v C N r tx q → FinS v C N r tx q → StageE σ₀ (.ready (.ok q)) (sd N tx + 3)
  | err {e n} : StageE σ₀ (.ready (.error e)) n

end StagesE

theorem stageE_stage {v C N r tx : Nat} {σ₀ : DistState} {c : VeriTile.Dist.Cursor (Except String Cursor)}
    {n : Nat} (h : StageE v C N r tx σ₀ c n) : Stage v C N r tx σ₀ c := by
  cases h with
  | start => exact .start
  | arr h => exact .arr h
  | q1 a b => exact .q1 a b
  | wait1 h => exact .wait1 h
  | q2 a b => exact .q2 a b
  | wrel a b => exact .wrel a b
  | qa _ a b => exact .qa a b
  | rel h => exact .rel h
  | q3 a b => exact .q3 a b
  | wait2 h => exact .wait2 h
  | q4 a b => exact .q4 a b
  | ld a b => exact .ld a b
  | sf _ a b => exact .sf a b
  | sync0 h => exact .sync0 h
  | sr1 a b => exact .sr1 a b
  | sync1 h => exact .sync1 h
  | fin a b => exact .fin a b
  | err => exact .err

theorem sd_ge (N tx : Nat) : 9 ≤ sd N tx := by unfold sd; split <;> omega

/-- The depth of a live stage is at most `sd + 3 ≤ 16`. -/
theorem stageE_le {v C N r tx : Nat} {σ₀ : DistState} {c : VeriTile.Dist.Cursor (Except String Cursor)}
    {n : Nat} (h : StageE v C N r tx σ₀ c n) (hc : ∀ e, c ≠ .ready (.error e)) : n ≤ sd N tx + 3 := by
  cases h <;> (simp only [sd, rd]; split_ifs <;> first | omega | exact absurd rfl (hc _))

theorem cursor_emit' {P : Type} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → P} {c : VeriTile.Dist.Cursor P}
    (hc : (Next.emitGroup h t k).cursor = some c) : c = .waiting h t k := by
  simp only [Next.cursor, Option.some.injEq] at hc; exact hc.symm

/-- A segment step moves a stage one depth further, or finishes from the last stage. -/
theorem stageE_next (v : Nat) {C N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hcount : 128 * N < 2 ^ 31) {σ₀ σ : DistState} {pc : Except String Cursor} {n : Nat}
    (h : StageE v C N r tx σ₀ (.ready pc) n) :
    (∀ c, ((prog v C N r tx).next pc σ).cursor = some c → StageE v C N r tx σ₀ c (n + 1)) ∧
    (((prog v C N r tx).next pc σ).cursor = none → (∃ e, pc = .error e) ∨ n = sd N tx + 3) := by
  generalize hc0 : (VeriTile.Dist.Cursor.ready pc : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at h
  cases h with
  | start =>
    cases hc0
    obtain ⟨k, hk, hK⟩ := genK24P_K1 v hr htx hcount σ₀ σ
    rw [hk]; exact ⟨fun c hc => by rw [cursor_emit' hc]; exact .arr hK, fun h => by simp [Next.cursor] at h⟩
  | q1 _ hQ =>
    cases hc0; obtain ⟨k, hk, hK⟩ := hQ σ
    rw [hk]; exact ⟨fun c hc => by rw [cursor_emit' hc]; exact .wait1 hK, fun h => by simp [Next.cursor] at h⟩
  | q2 _ hQ =>
    cases hc0
    by_cases hlt : tx < N
    · obtain ⟨k, hk, hK⟩ := (q2_next hQ σ).1 hlt
      rw [hk]; exact ⟨fun c hc => by rw [cursor_emit' hc]; exact .wrel hlt hK,
        fun h => by simp [Next.cursor] at h⟩
    · obtain ⟨k, hk, hK⟩ := (q2_next hQ σ).2 (Nat.le_of_not_lt hlt)
      rw [hk]
      have : 4 + 1 = rd N tx := by simp [rd, hlt]
      exact ⟨fun c hc => by rw [cursor_emit' hc, this]; exact .rel hK, fun h => by simp [Next.cursor] at h⟩
  | qa hlt _ hQ =>
    cases hc0; obtain ⟨k, hk, hK⟩ := hQ σ
    rw [hk]
    have : 6 + 1 = rd N tx := by simp [rd, hlt]
    exact ⟨fun c hc => by rw [cursor_emit' hc, this]; exact .rel hK, fun h => by simp [Next.cursor] at h⟩
  | q3 _ hQ =>
    cases hc0; obtain ⟨k, hk, hK⟩ := hQ σ
    rw [hk]; exact ⟨fun c hc => by rw [cursor_emit' hc]; exact .wait2 hK, fun h => by simp [Next.cursor] at h⟩
  | q4 _ hQ =>
    cases hc0
    by_cases hlt : tx < N
    · obtain ⟨k, hk, hK⟩ := (hQ σ).1 hlt
      rw [hk]; exact ⟨fun c hc => by rw [cursor_emit' hc]; exact .ld hlt hK, fun h => by simp [Next.cursor] at h⟩
    · obtain ⟨k, hk, hK⟩ := (hQ σ).2 (Nat.le_of_not_lt hlt)
      rw [hk]
      have : rd N tx + 3 + 1 = sd N tx := by simp [sd, rd, hlt]
      exact ⟨fun c hc => by rw [cursor_emit' hc, this]; exact .sync0 hK, fun h => by simp [Next.cursor] at h⟩
  | sf hlt _ hQ =>
    cases hc0; obtain ⟨k, hk, hK⟩ := hQ σ
    rw [hk]
    have : rd N tx + 5 + 1 = sd N tx := by simp [sd, rd, hlt]
    exact ⟨fun c hc => by rw [cursor_emit' hc, this]; exact .sync0 hK, fun h => by simp [Next.cursor] at h⟩
  | sr1 _ hQ =>
    cases hc0; obtain ⟨k, hk, hK⟩ := hQ σ
    rw [hk]; exact ⟨fun c hc => by rw [cursor_emit' hc]; exact .sync1 hK, fun h => by simp [Next.cursor] at h⟩
  | fin _ hQ =>
    cases hc0; rw [hQ.2.2.2 σ]
    exact ⟨fun c hc => by simp [Next.cursor] at hc, fun _ => .inr rfl⟩
  | err =>
    cases hc0; rw [progP_error]
    exact ⟨fun c hc => by simp [Next.cursor] at hc, fun _ => .inl ⟨_, rfl⟩⟩
  | _ => cases hc0

/-- A group that fires moves a stage one depth further (the error state of a refused load at any
depth). -/
theorem stageE_fire {P : Type} {l : Launch P} {a : Agent} {s final : Machine} {v C N r tx : Nat}
    {σ₀ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {vs : List (Option VeriTile.Triton.MemCell)} {n : Nat}
    (hs : StageE v C N r tx σ₀ (.waiting h t k) n) (g : FireGroup l a s (h :: t) final vs) :
    StageE v C N r tx σ₀ (.ready (k vs)) (n + 1) := by
  generalize hc0 : (VeriTile.Dist.Cursor.waiting h t k : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at hs
  cases hs with
  | arr hK => cases hc0; obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .q1 hS hQ
  | wait1 hK => cases hc0; obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .q2 hS hQ
  | wrel hlt hK => cases hc0; obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .qa hlt hS hQ
  | rel hK => cases hc0; obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .q3 hS hQ
  | wait2 hK => cases hc0; obtain ⟨p, hp, hS, hQ⟩ := hK vs; rw [hp]; exact .q4 hS hQ
  | ld hlt hK =>
    cases hc0
    rw [fireGroup_load rfl rfl g]
    cases hv : MemCut.loadValue (s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩) with
    | ok w => obtain ⟨q, hq, hS, hQ⟩ := hK.1 _ w hv; rw [hq]; exact .sf hlt hS hQ
    | error e => rw [hK.2 _ e hv]; exact .err
  | sync0 hK => cases hc0; obtain ⟨p, hp, hc, ha, hQ⟩ := hK vs; rw [hp]; exact .sr1 (segOwn_nil hc ha) hQ
  | sync1 hK =>
    cases hc0
    obtain ⟨p, hp, hQ⟩ := hK vs
    rw [hp]; exact .fin (segOwn_fin hQ.1 hQ.2.1) hQ
  | _ => cases hc0

theorem stageE_ready_ne {v C N r tx : Nat} {σ₀ : DistState} {q : Cursor} {n : Nat}
    (h : StageE v C N r tx σ₀ (.ready (.ok q)) n) : n ≠ 1 ∧ n ≠ rd N tx ∧ n ≠ sd N tx := by
  generalize hc0 : (VeriTile.Dist.Cursor.ready (Except.ok q) :
    VeriTile.Dist.Cursor (Except String Cursor)) = c0 at h
  cases h <;> (try cases hc0) <;> (unfold sd rd; split_ifs <;> omega)

theorem stageE_waiting_at {v C N r tx : Nat} {σ₀ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor} {n : Nat}
    (hs : StageE v C N r tx σ₀ (.waiting h t k) n) :
    (n = 1 → h = eArr r tx) ∧ (n = rd N tx → h = eRel r tx) ∧
      (n = sd N tx → h = eSync r tx (2 * 0)) := by
  generalize hc0 : (VeriTile.Dist.Cursor.waiting h t k : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at hs
  cases hs <;> (try cases hc0) <;>
    (unfold sd rd; split_ifs <;> refine ⟨?_, ?_, ?_⟩ <;> intro hn <;> first | rfl | omega)

open Classical in
/-- The number of steps of agent `a` in a schedule. -/
noncomputable def cnt (a : Agent) (xs : Schedule) : Nat := xs.countP fun c => decide (c = .agent a)

open Classical in
theorem cnt_snoc (a : Agent) (xs : Schedule) (c : Choice) :
    cnt a (xs ++ [c]) = cnt a xs + if c = .agent a then 1 else 0 := by
  classical
  simp only [cnt, List.countP_append, List.countP_singleton]
  split_ifs <;> simp_all

/-- The patched-221 arrival of thread `tx` of rank `r`. -/
def tokS (r tx : Nat) : Occurrence := .issued (genAgent r tx) (eSync r tx (2 * 0))

/-- **The depth invariant.** Each thread of a run from the start is at the stage of depth equal
to its number of steps, finishes at depth `sd + 4`, and has issued its arrival from depth 2, its
release arrival from depth `rd + 1` and its patched-221 arrival past depth `sd`. -/
def EInv (v C N : Nat) (σ₀ : DistState) (pre : Schedule) (s : Config (Except String Cursor)) : Prop :=
  ∀ r tx, r < N → tx < 128 →
    (∀ c, s.pc (genAgent r tx) = some c → StageE v C N r tx σ₀ c (cnt (genAgent r tx) pre)) ∧
    (s.pc (genAgent r tx) = none → cnt (genAgent r tx) pre = sd N tx + 4) ∧
    (2 ≤ cnt (genAgent r tx) pre → tokA r tx ∈ s.history) ∧
    (rd N tx + 1 ≤ cnt (genAgent r tx) pre → tokR r tx ∈ s.history) ∧
    (sd N tx < cnt (genAgent r tx) pre → tokS r tx ∈ s.history)

theorem eInv_initial (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (σ : DistState) :
    EInv v C N σ₀ [] ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) := by
  intro r tx hr htx
  have hst := (genK24P_thread_run_fill (C := C) v env hr hN htx hσ hcount).1
  have h0 : cnt (genAgent r tx) [] = 0 := rfl
  simp only [h0, Launch.initial, hst, Option.map_some, Option.some.injEq]
  refine ⟨fun c hc => ?_, (fun h => by cases h), (by omega), (by omega), (by omega)⟩
  subst hc; exact .start

theorem eInv_step (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {pre : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (hrun : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre s)
    (hE : EInv v C N σ₀ pre s) (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) :
    EInv v C N σ₀ (pre ++ [c]) t := by
  obtain ⟨hpend, hag, -⟩ := genK24P_run_inv v env hN hσ hcount hrun
  intro r tx hr htx
  obtain ⟨e1, e2, e3, e4, e5⟩ := hE r tx hr htx
  cases st with
  | segment atPC code owner access success =>
    rename_i b pc seg mem
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hag _ _ atPC
    have hhist : ∀ o ∈ s.history, o ∈ s.history ++
        [Occurrence.segment (genAgent rb tb) (seg.reads s.mem) (seg.writes s.mem)] :=
      fun o ho => List.mem_append_left _ ho
    by_cases hab : genAgent r tx = genAgent rb tb
    · obtain ⟨rfl, rfl⟩ := genAgent_inj hab
      have hc : cnt (genAgent r tx) (pre ++ [.agent (genAgent r tx)]) = cnt (genAgent r tx) pre + 1 := by
        rw [cnt_snoc]; simp
      rw [hc]
      have hprog : (genK24NLaunch (plan128 v) env σ₀ C N).program (genAgent r tx) = prog v C N r tx :=
        genK24P_program _ env σ₀ hr htx
      have hst := e1 _ atPC
      cases pc with
      | error e =>
        subst code; rw [hprog] at success
        simp [prog, progP, Nested.program] at success
      | ok q =>
      obtain ⟨n1, n2, n3⟩ := stageE_ready_ne hst
      obtain ⟨hn1, hn2⟩ := stageE_next v hr htx hcount (σ := s.mem) hst
      simp only [Function.update_self, hprog]
      refine ⟨hn1, fun h => ?_, fun h => hhist _ (e3 (by omega)), fun h => hhist _ (e4 (by omega)),
        fun h => hhist _ (e5 (by omega))⟩
      rcases hn2 h with ⟨e, he⟩ | h'
      · cases he
      · omega
    · have hc : cnt (genAgent r tx) (pre ++ [.agent (genAgent rb tb)]) = cnt (genAgent r tx) pre := by
        rw [cnt_snoc]; simp [Ne.symm hab]
      rw [hc]
      simp only [Function.update_of_ne hab]
      exact ⟨e1, e2, fun hn => hhist _ (e3 hn), fun hn => hhist _ (e4 hn), fun hn => hhist _ (e5 hn)⟩
  | fire atPC owned events =>
    rename_i b h t' k final values
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hag _ _ atPC
    have hh := fireGroup_history events
    have hhist : ∀ o ∈ s.history, o ∈ final.history := fun o ho => by
      rw [hh]; exact List.mem_append_left _ ho
    by_cases hab : genAgent r tx = genAgent rb tb
    · obtain ⟨rfl, rfl⟩ := genAgent_inj hab
      have hc : cnt (genAgent r tx) (pre ++ [.agent (genAgent r tx)]) = cnt (genAgent r tx) pre + 1 := by
        rw [cnt_snoc]; simp
      rw [hc]
      have hst := e1 _ atPC
      obtain ⟨w1, w5, ws⟩ := stageE_waiting_at hst
      have hmine : Occurrence.issued (genAgent r tx) h ∈ final.history := by
        rw [hh]; exact List.mem_append_right _ (List.mem_map.2 ⟨h, List.mem_cons_self, rfl⟩)
      simp only [Function.update_self]
      refine ⟨fun c hc => ?_, (fun hnone => by cases hnone), fun h2 => ?_, fun h6 => ?_, fun hsd => ?_⟩
      · simp only [Option.some.injEq] at hc; subst hc; exact stageE_fire hst events
      · by_cases hn : 2 ≤ cnt (genAgent r tx) pre
        · exact hhist _ (e3 hn)
        · rw [w1 (by omega)] at hmine; exact hmine
      · by_cases hn : rd N tx + 1 ≤ cnt (genAgent r tx) pre
        · exact hhist _ (e4 hn)
        · rw [w5 (by omega)] at hmine; exact hmine
      · by_cases hn : sd N tx < cnt (genAgent r tx) pre
        · exact hhist _ (e5 hn)
        · rw [ws (by omega)] at hmine; exact hmine
    · have hc : cnt (genAgent r tx) (pre ++ [.agent (genAgent rb tb)]) = cnt (genAgent r tx) pre := by
        rw [cnt_snoc]; simp [Ne.symm hab]
      rw [hc]
      simp only [Function.update_of_ne hab]
      exact ⟨e1, e2, fun hn => hhist _ (e3 hn), fun hn => hhist _ (e4 hn), fun hn => hhist _ (e5 hn)⟩
  | deliver outstanding =>
    rw [hpend] at outstanding; simp at outstanding

theorem genK24P_run_einv (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    EInv v C N σ₀ sched f := by
  suffices ∀ pre s, Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre s → EInv v C N σ₀ pre s →
      ∀ {sched f}, Run (genK24NLaunch (plan128 v) env σ₀ C N) s sched f →
        EInv v C N σ₀ (pre ++ sched) f by
    simpa using this [] _ (.nil _) (eInv_initial v env hN hσ hcount σ) run
  intro pre s hpre hE sched f run
  induction run generalizing pre with
  | nil => simpa using hE
  | cons st _ ih =>
    have := ih (pre ++ [_]) (run_snoc hpre st) (eInv_step v env hN hσ hcount hpre hE st)
    simpa using this

/-- An occurrence whose event bumps counter `c`. -/
def IsCnt (c : Counter) (o : Occurrence) : Bool :=
  match o.event? with
  | some x => decide (x.2.bump?.map Bump.counter = some c)
  | none => Bool.false

/-- The value of a counter after a history whose bumps of it all add one. -/
theorem value_cnt (init : Counter → Nat) (c : Counter) (h : List Occurrence)
    (hadd : ∀ o ∈ h, IsCnt c o = Bool.true → ∃ a m, o.event? = some (a, .bump ⟨c, .add, 1, m⟩)) :
    Counter.value init (h.filterMap Occurrence.event?) c = init c + (h.filter (IsCnt c)).length := by
  induction h using List.reverseRecOn with
  | nil => rfl
  | append_singleton l o ih =>
    have ih' := ih (fun o' ho' => hadd o' (List.mem_append_left _ ho'))
    simp only [Counter.value, List.filterMap_append, List.foldl_append, List.filter_append,
      List.length_append] at ih' ⊢
    rw [ih']
    by_cases hc : IsCnt c o = Bool.true
    · obtain ⟨a, m, he⟩ := hadd o (by simp) hc
      simp [he, hc, Event.bump?, SignalOp.apply]
      exact Nat.add_assoc _ _ _
    · have hf : [o].filter (IsCnt c) = [] := by simp [hc]
      rw [hf]
      cases he : o.event? with
      | none => simp [he]
      | some x =>
        have hx : x.2.bump?.map Bump.counter ≠ some c := by simpa [IsCnt, he] using hc
        cases hb : x.2.bump? with
        | none => simp [he, hb]
        | some b =>
          have hbc : b.counter ≠ c := by simpa [hb] using hx
          simp [he, hb, hbc]

/-- Every bump of a run of the generated launch adds one. -/
theorem genK24P_bump_add (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) (c : Counter) :
    ∀ o ∈ f.history, IsCnt c o = Bool.true → ∃ a m, o.event? = some (a, .bump ⟨c, .add, 1, m⟩) := by
  intro o ho hc
  cases o with
  | segment => simp [IsCnt, Occurrence.event?] at hc
  | delivered a t i => exact absurd ho ((genK24P_run_no_delivery v env hN hσ hcount run).2 a t i)
  | issued a x =>
    obtain ⟨-, -, -, -, -, -, hg⟩ := genK24P_run_events v env hN hσ hcount run ho
    simp only [IsCnt, Occurrence.event?, decide_eq_true_eq] at hc ⊢
    rcases hg with ⟨m, he⟩ | ⟨n, he⟩ | ⟨r, d, he⟩ | ⟨r, tx, he⟩ | ⟨c', k, he⟩ <;> rw [he] at hc ⊢
    · simp [Event.bump?] at hc; subst hc; exact ⟨_, m, rfl⟩
    · simp [Event.bump?] at hc
    · simp [BlocksCut.wordRelease, Event.bump?] at hc; subst hc; exact ⟨_, _, rfl⟩
    · simp [Event.bump?] at hc
    · unfold SyncCut.half at hc ⊢
      split_ifs at hc ⊢
      · simp [Event.bump?] at hc; subst hc; exact ⟨_, _, rfl⟩
      · simp [Event.bump?] at hc

open Classical in
theorem filter_len_ge {α : Type} {h : List Occurrence} {P : Occurrence → Bool}
    (S : Finset α) (g : α → Occurrence) (hinj : Set.InjOn g S)
    (hmem : ∀ i ∈ S, g i ∈ h ∧ P (g i) = Bool.true) : S.card ≤ (h.filter P).length :=
  calc S.card ≤ (h.filter P).toFinset.card :=
        Finset.card_le_card_of_injOn g (by intro i hi; simpa [List.mem_filter] using hmem i hi) hinj
    _ ≤ (h.filter P).length := List.toFinset_card_le _

/-- A blocked single wait on a counter other than a word fails its condition. -/
theorem blocked_singleton {P : Type} {l : Launch P} {a : Agent} {s : Machine} {x : Emission}
    {c : Counter} {cmp : Cmp} {n : Nat} {m : VeriTile.Dist.Mode} (hb : BlockedGroup l a s [x])
    (hpend : s.pending = []) (hx : x.event = .wait c cmp n m) (hc : ∀ p, c ≠ .word p) :
    ¬ cmp.holds (Counter.value l.initialCount s.trace c) n := by
  obtain ⟨pre, y, post, mid, vs, he, g, -, -, hbm⟩ := hb
  cases pre with
  | cons z zs => simp at he
  | nil =>
    simp only [List.nil_append, List.cons.injEq] at he
    obtain ⟨rfl, -⟩ := he
    cases g
    rcases hbm with hpf | ⟨c', cmp', n', m', actual, -, hev, hcnt, hh⟩
    · exact (not_pendingFence_nil hpend _ hpf).elim
    · rw [hx] at hev
      cases hev
      have hread : s.count? l.initialCount c = some (Counter.value l.initialCount s.trace c) := by
        cases c with
        | word p' => exact absurd rfl (hc p')
        | _ => rfl
      rw [hread] at hcnt
      cases hcnt
      exact hh

/-- The word of a release holds a natural number in every state of a run (piece 1). -/
theorem genK24P_word_nat (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (hlt : tx < N) : ∃ n : Nat, f.mem.cell (wordOf r tx) = .of .nat n := by
  have hv := genK24P_word_value v env hN hσ hcount run (r := tx) (t := r) hr hlt (by omega)
  obtain ⟨n, hn⟩ := h1 tx r hlt hr
  by_cases hm : Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ f.history
  · exact ⟨_, hv.2 hm n hn⟩
  · exact ⟨n, (hv.1 hm).trans hn⟩

/-- **Deadlock freedom.** In every state of every run with a live generated thread, some thread
can take a step (pieces 1 and 2, `K24SignalSymm`, `N ≤ 128`; no `K24CounterInit`). A wait blocks
only while an arrival it counts is missing, and the missing arrival's thread can step. -/
theorem genK24P_live (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (hsym : K24SignalSymm env) {pre : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre f)
    {r0 tx0 : Nat} (hr0 : r0 < N) (htx0 : tx0 < 128) (hl : f.pc (genAgent r0 tx0) ≠ none) :
    ∃ b u, step (genK24NLaunch (plan128 v) env σ₀ C N) f (.agent b) u := by
  by_contra hno
  have hns : ∀ b u, ¬ step (genK24NLaunch (plan128 v) env σ₀ C N) f (.agent b) u :=
    fun b u hs => hno ⟨b, u, hs⟩
  obtain ⟨hpend, -, -⟩ := genK24P_run_inv v env hN hσ hcount run
  have hE := genK24P_run_einv v env hN hσ hcount run
  have hfree := genK24P_noInit v env hN hσ hcount run
  have hc0 : ∀ p, BlocksCut.counter 0 ≠ .word p := by intro p h; cases h
  have hph : ∀ r p, SyncCut.phaseObject ⟨r, [0]⟩ 128 ≠ .word p := by
    intro r p h; simp [SyncCut.phaseObject] at h
  have hcls : ∀ r tx, r < N → tx < 128 →
      f.pc (genAgent r tx) = none ∨
      (cnt (genAgent r tx) pre = 3 ∧ ¬ 128 * N ≤ Counter.value
        (genK24NLaunch (plan128 v) env σ₀ C N).initialCount f.trace (BlocksCut.counter 0)) ∨
      (cnt (genAgent r tx) pre = rd N tx + 2 ∧ ¬ 2 * (128 * N) ≤ Counter.value
        (genK24NLaunch (plan128 v) env σ₀ C N).initialCount f.trace (BlocksCut.counter 0)) ∨
      (cnt (genAgent r tx) pre = sd N tx + 2 ∧ ¬ 128 ≤ Counter.value
        (genK24NLaunch (plan128 v) env σ₀ C N).initialCount f.trace (SyncCut.phaseObject ⟨r, [0]⟩ 128)) := by
    intro r tx hr htx
    cases hpc : f.pc (genAgent r tx) with
    | none => exact .inl rfl
    | some c =>
      right
      have hst := (hE r tx hr htx).1 c hpc
      have hreach := (run_reach run).1 _ _ hpc
      have seg_ns : ∀ q, c = .ready (.ok q) → False := fun q hc => by
        subst hc
        obtain ⟨u, hu⟩ := genK24P_seg_step v env hN hσ hcount run hr htx hpc
        exact hns _ _ hu
      have fire_ns : ∀ {h t k}, c = .waiting h t k →
          (∃ final vs, FireGroup (genK24NLaunch (plan128 v) env σ₀ C N) (genAgent r tx) f.toMachine
            (h :: t) final vs) → False := by
        intro h t k hc ⟨final, vs, g⟩
        subst hc
        exact hns _ _ (.fire hpc (genK24P_groups_within v env hN hσ hcount hreach) g)
      generalize cnt (genAgent r tx) pre = n at hst ⊢
      cases hst with
      | err => exact absurd hpc (genK24P_no_err v env hN hσ hcount hN128 h1 h2 run _ _)
      | start => exact (seg_ns _ rfl).elim
      | q1 => exact (seg_ns _ rfl).elim
      | q2 => exact (seg_ns _ rfl).elim
      | qa => exact (seg_ns _ rfl).elim
      | q3 => exact (seg_ns _ rfl).elim
      | q4 => exact (seg_ns _ rfl).elim
      | sf => exact (seg_ns _ rfl).elim
      | sr1 => exact (seg_ns _ rfl).elim
      | fin => exact (seg_ns _ rfl).elim
      | arr => exact (fire_ns rfl (single_bump_fires rfl rfl hc0 hpend)).elim
      | wrel hlt =>
        exact (fire_ns rfl (xrel_fires hpend hfree hsym
          (genK24P_word_nat v env hN hσ hcount hN128 h1 run hr hlt))).elim
      | rel => exact (fire_ns rfl (rel_fires hpend)).elim
      | ld hlt =>
        refine (fire_ns rfl (single_load rfl rfl ?_ (not_inFlight_noInit hfree _) hpend)).elim
        simp [AccessibleAt, Accessible, eLd, genAgent, Agent.rankOf]
      | sync0 =>
        exact (fire_ns rfl (single_bump_fires (b := ⟨SyncCut.phaseObject ⟨r, [0]⟩ 128, .add, 1,
          .atomic .cta .release⟩) (by simp [eSync, SyncCut.half]) rfl (hph r) hpend)).elim
      | wait1 =>
        rcases single_wait (l := genK24NLaunch (plan128 v) env σ₀ C N) (a := genAgent r tx)
          (s := f.toMachine) (x := eWait1 N r tx) rfl rfl hc0 hpend with hf | hb
        · exact (fire_ns rfl hf).elim
        · exact .inl ⟨rfl, blocked_singleton hb hpend rfl hc0⟩
      | wait2 =>
        rcases single_wait (l := genK24NLaunch (plan128 v) env σ₀ C N) (a := genAgent r tx)
          (s := f.toMachine) (x := eWait2 N r tx) rfl rfl hc0 hpend with hf | hb
        · exact (fire_ns rfl hf).elim
        · exact .inr (.inl ⟨rfl, blocked_singleton hb hpend rfl hc0⟩)
      | sync1 =>
        have hx : (eSync r tx (2 * 0 + 1)).event =
            .wait (SyncCut.phaseObject ⟨r, [0]⟩ 128) .ge 128 (.atomic .cta .acquire) := by
          simp [eSync, SyncCut.half]
        rcases single_wait (l := genK24NLaunch (plan128 v) env σ₀ C N) (a := genAgent r tx)
          (s := f.toMachine) hx rfl (hph r) hpend with hf | hb
        · exact (fire_ns rfl hf).elim
        · exact .inr (.inr ⟨rfl, blocked_singleton hb hpend hx (hph r)⟩)
  have hcnt : ∀ r tx, r < N → tx < 128 → f.pc (genAgent r tx) = none →
      cnt (genAgent r tx) pre = sd N tx + 4 := fun r tx hr htx => (hE r tx hr htx).2.1
  have hsd : ∀ tx, 9 ≤ sd N tx ∧ sd N tx ≤ 13 := fun tx => by unfold sd; split <;> omega
  have hrd : ∀ tx, 5 ≤ rd N tx ∧ rd N tx + 4 ≤ sd N tx := fun tx => by unfold rd sd; split <;> omega
  have hval := value_cnt (genK24NLaunch (plan128 v) env σ₀ C N).initialCount
  -- every thread has arrived: counter 0 reaches `128 N`
  have hA : 128 * N ≤ Counter.value (genK24NLaunch (plan128 v) env σ₀ C N).initialCount f.trace
      (BlocksCut.counter 0) := by
    rw [Machine.trace, hval _ _ (genK24P_bump_add v env hN hσ hcount run _)]
    refine le_trans ?_ (Nat.le_add_left _ _)
    have := filter_len_ge (h := f.history) (P := IsCnt (BlocksCut.counter 0))
      (Finset.range N ×ˢ Finset.range 128) (fun p => tokA p.1 p.2) ?_ ?_
    · simpa [Finset.card_product, Nat.mul_comm] using this
    · rintro ⟨r, tx⟩ - ⟨r', tx'⟩ - he
      simp only [tokA, Occurrence.issued.injEq] at he
      obtain ⟨rfl, rfl⟩ := genAgent_inj he.1; rfl
    · rintro ⟨r, tx⟩ hp
      simp only [Finset.mem_product, Finset.mem_range] at hp
      refine ⟨(hE r tx hp.1 hp.2).2.2.1 ?_, by simp [IsCnt, tokA, eArr, Occurrence.event?, Event.bump?]⟩
      rcases hcls r tx hp.1 hp.2 with h | h | h | h
      · rw [hcnt r tx hp.1 hp.2 h]; omega
      · omega
      · omega
      · have := hsd tx; have := hrd tx; omega
  have hW1 : ∀ r tx, r < N → tx < 128 → rd N tx + 2 ≤ cnt (genAgent r tx) pre ∨ f.pc (genAgent r tx) = none := by
    intro r tx hr htx
    rcases hcls r tx hr htx with h | h | h | h
    · exact .inr h
    · exact absurd hA h.2
    · omega
    · have := hsd tx; have := hrd tx; omega
  have hB : 2 * (128 * N) ≤ Counter.value (genK24NLaunch (plan128 v) env σ₀ C N).initialCount f.trace
      (BlocksCut.counter 0) := by
    rw [Machine.trace, hval _ _ (genK24P_bump_add v env hN hσ hcount run _)]
    refine le_trans ?_ (Nat.le_add_left _ _)
    have h7 : ∀ r tx, r < N → tx < 128 → rd N tx + 2 ≤ cnt (genAgent r tx) pre := fun r tx hr htx => by
      rcases hW1 r tx hr htx with h | h
      · exact h
      · rw [hcnt r tx hr htx h]; have := hsd tx; have := hrd tx; omega
    have := filter_len_ge (h := f.history) (P := IsCnt (BlocksCut.counter 0))
      (Finset.range N ×ˢ Finset.range 256)
      (fun p => if p.2 < 128 then tokA p.1 p.2 else tokR p.1 (p.2 - 128)) ?_ ?_
    · simp only [Finset.card_product, Finset.card_range] at this; omega
    · rintro ⟨r, j⟩ hj ⟨r', j'⟩ hj' he
      simp only [Finset.coe_product, Set.mem_prod, Finset.coe_range, Set.mem_Iio] at hj hj'
      simp only at he
      split_ifs at he with ha hb hb
      · simp only [tokA, Occurrence.issued.injEq] at he
        obtain ⟨rfl, rfl⟩ := genAgent_inj he.1; rfl
      · simp [tokA, tokR, eArr, eRel] at he
      · simp [tokA, tokR, eArr, eRel] at he
      · simp only [tokR, Occurrence.issued.injEq] at he
        obtain ⟨rfl, h⟩ := genAgent_inj he.1
        simp only [Prod.mk.injEq, true_and]; omega
    · rintro ⟨r, j⟩ hp
      simp only [Finset.mem_product, Finset.mem_range] at hp
      simp only
      split_ifs with hj
      · exact ⟨(hE r j hp.1 hj).2.2.1 (by have := h7 r j hp.1 hj; have := hrd j; omega),
          by simp [IsCnt, tokA, eArr, Occurrence.event?, Event.bump?]⟩
      · exact ⟨(hE r (j - 128) hp.1 (by omega)).2.2.2.1 (by have := h7 r (j - 128) hp.1 (by omega); omega),
          by simp [IsCnt, tokR, eRel, Occurrence.event?, Event.bump?]⟩
  have hS : ∀ r tx, r < N → tx < 128 → sd N tx < cnt (genAgent r tx) pre := by
    intro r tx hr htx
    rcases hcls r tx hr htx with h | h | h | h
    · rw [hcnt r tx hr htx h]; omega
    · exact absurd hA h.2
    · exact absurd hB h.2
    · omega
  have hP : ∀ r, r < N → 128 ≤ Counter.value (genK24NLaunch (plan128 v) env σ₀ C N).initialCount
      f.trace (SyncCut.phaseObject ⟨r, [0]⟩ 128) := by
    intro r hr
    rw [Machine.trace, hval _ _ (genK24P_bump_add v env hN hσ hcount run _)]
    refine le_trans ?_ (Nat.le_add_left _ _)
    have := filter_len_ge (h := f.history) (P := IsCnt (SyncCut.phaseObject ⟨r, [0]⟩ 128))
      (Finset.range 128) (fun tx => tokS r tx) ?_ ?_
    · simpa using this
    · rintro tx - tx' - he
      simp only [tokS, Occurrence.issued.injEq] at he
      exact (genAgent_inj he.1).2
    · intro tx htx
      simp only [Finset.mem_range] at htx
      exact ⟨(hE r tx hr htx).2.2.2.2 (hS r tx hr htx),
        by simp [IsCnt, tokS, eSync, SyncCut.half, Occurrence.event?, Event.bump?]⟩
  rcases hcls r0 tx0 hr0 htx0 with h | h | h | h
  · exact hl h
  · exact h.2 hA
  · exact h.2 hB
  · exact h.2 (hP r0 hr0)

theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {xs ys : Schedule}
    (r1 : Run l s xs t) (r2 : Run l t ys u) : Run l s (xs ++ ys) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- **`Completes`** for the generated launch, under pieces 1 and 2, the new named premise
`K24SignalSymm` and `N ≤ 128`, with no `K24CounterInit`. The schedule is built by the measure
`∑ (15 - steps of the thread)` over the `128 N` threads: each step of a thread raises its count
by one, the count never passes `sd + 4 ≤ 15` (`genK24P_run_einv`), and while a thread is live
some thread can step (`genK24P_live`). The completing run is race-free by `genK24P_drf`. -/
theorem genK24P_completes (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (hsym : K24SignalSymm env) : Completes (genK24NLaunch (plan128 v) env σ₀ C N) σ := by
  let M : Schedule → Nat := fun pre =>
    ∑ p ∈ Finset.range N ×ˢ Finset.range 128, (17 - cnt (genAgent p.1 p.2) pre)
  suffices ∀ m pre s, Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre s → M pre = m →
      ∃ rest g, Run (genK24NLaunch (plan128 v) env σ₀ C N) s rest g ∧ Complete g by
    obtain ⟨rest, g, hr, hc⟩ := this _ [] _ (.nil _) rfl
    exact ⟨rest, g, hr, hc, genK24P_drf v env hN hσ hcount σ rest g hr⟩
  intro m
  induction m using Nat.strong_induction_on with
  | _ m ih =>
  intro pre s hrun hM
  obtain ⟨hpend, hag, -⟩ := genK24P_run_inv v env hN hσ hcount hrun
  by_cases hdone : ∀ r tx, r < N → tx < 128 → s.pc (genAgent r tx) = none
  · refine ⟨[], s, .nil _, fun a => ?_, fun o ho => by rw [hpend] at ho; cases ho⟩
    cases hpc : s.pc a with
    | none => rfl
    | some c =>
      obtain ⟨r, tx, hr, htx, rfl⟩ := hag _ _ hpc
      rw [hdone r tx hr htx] at hpc; cases hpc
  · push Not at hdone
    obtain ⟨r0, tx0, hr0, htx0, hl⟩ := hdone
    obtain ⟨b, u, st⟩ := genK24P_live v env hN hσ hcount hN128 h1 h2 hsym hrun hr0 htx0 hl
    have hbc : ∃ c, s.pc b = some c := by
      cases st with
      | segment atPC => exact ⟨_, atPC⟩
      | fire atPC => exact ⟨_, atPC⟩
    obtain ⟨c, hbc⟩ := hbc
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hag _ _ hbc
    have hrun' := run_snoc hrun st
    have hE' := genK24P_run_einv v env hN hσ hcount hrun'
    have hle : cnt (genAgent rb tb) (pre ++ [.agent (genAgent rb tb)]) ≤ 17 := by
      have h11 : sd N tb ≤ 13 := by unfold sd; split <;> omega
      cases hpc : u.pc (genAgent rb tb) with
      | none => rw [(hE' rb tb hrb htb).2.1 hpc]; omega
      | some c' =>
        have := stageE_le ((hE' rb tb hrb htb).1 c' hpc) (fun e he => by
          subst he; exact genK24P_no_err v env hN hσ hcount hN128 h1 h2 hrun' _ e hpc)
        omega
    have hlt : M (pre ++ [.agent (genAgent rb tb)]) < M pre := by
      apply Finset.sum_lt_sum
      · rintro ⟨r, tx⟩ -
        rw [cnt_snoc]; split_ifs <;> omega
      · refine ⟨(rb, tb), by simp [hrb, htb], ?_⟩
        rw [cnt_snoc] at hle ⊢
        simp only [if_true] at hle ⊢
        omega
    obtain ⟨rest, g, hr, hc⟩ := ih _ (hM ▸ hlt) _ _ hrun' rfl
    exact ⟨_ :: rest, g, .cons st hr, hc⟩

/-! ## Round 10: the hand image moves along `k24Next` edges -/

/-- One edge of the hand program of rank `rr` (`repairedK24Launch`, no peer probe). -/
def HandEdge (N : Nat) (v : NotifyVariant) (rr : Fin N) (p p' : K24PC) : Prop :=
  ∃ h t k, k24Next N v Bool.false rr p = .emitGroup h t k ∧ ∀ vs, k vs = p'

/-- The hand image of a thread, with a finished thread at `.done`. -/
noncomputable def handImg (N : Nat) (s : Config (Except String Cursor)) (r tx : Nat) : K24PC :=
  (handPC N s r tx).getD .done

/-- The position of an image on the hand chain `.zeroCtrl → .barrierArrive → .barrierWait → .done`. -/
def chainPos : K24PC → Nat
  | .zeroCtrl .. => 0
  | .barrierArrive => 1
  | .barrierWait => 2
  | .peerProbe => 3
  | .done => 3

/-- The hand rank program walks from `.zeroCtrl s slot` (`s < N`) to `.barrierArrive`. -/
theorem zero_path (N : Nat) (v : NotifyVariant) (rr : Fin N) :
    ∀ d s (slot : Fin 4), 4 * (N - s) - slot.val = d → s < N →
      Relation.ReflTransGen (HandEdge N v rr) (.zeroCtrl s slot) .barrierArrive := by
  intro d
  induction d using Nat.strong_induction_on with
  | _ d ih =>
  intro s slot hd hs
  refine Relation.ReflTransGen.head ⟨_, _, _, rfl, fun _ => rfl⟩ ?_
  split_ifs with h1 h2
  · exact ih _ (by show 4 * (N - s) - (slot.val + 1) < d; omega) s _ rfl hs
  · exact ih _ (by show 4 * (N - (s + 1)) - 0 < d; omega) (s + 1) _ rfl h2
  · exact .refl

/-- Along the chain, every later image is reached by hand edges. -/
theorem chain_path (N : Nat) (hN : 0 < N) (v : NotifyVariant) (rr : Fin N) {p p' : K24PC}
    (hp : p = .zeroCtrl 0 ⟨0, by decide⟩ ∨ p = .barrierArrive ∨ p = .barrierWait ∨ p = .done)
    (hp' : p' = .zeroCtrl 0 ⟨0, by decide⟩ ∨ p' = .barrierArrive ∨ p' = .barrierWait ∨ p' = .done)
    (hle : chainPos p ≤ chainPos p') : Relation.ReflTransGen (HandEdge N v rr) p p' := by
  have zA := zero_path N v rr _ 0 ⟨0, by decide⟩ rfl hN
  have AW : Relation.ReflTransGen (HandEdge N v rr) .barrierArrive .barrierWait :=
    .single ⟨_, _, _, rfl, fun _ => rfl⟩
  have WD : Relation.ReflTransGen (HandEdge N v rr) .barrierWait .done :=
    .single ⟨_, _, _, rfl, fun _ => rfl⟩
  rcases hp with rfl | rfl | rfl | rfl <;> rcases hp' with rfl | rfl | rfl | rfl <;>
    simp only [chainPos] at hle <;>
    first | omega | exact .refl | exact zA | exact zA.trans AW | exact (zA.trans AW).trans WD |
      exact AW | exact AW.trans WD

theorem handImg_cases (N : Nat) (s : Config (Except String Cursor)) (r tx : Nat) :
    handImg N s r tx = .zeroCtrl 0 ⟨0, by decide⟩ ∨ handImg N s r tx = .barrierArrive ∨
      handImg N s r tx = .barrierWait ∨ handImg N s r tx = .done := by
  unfold handImg handPC; split_ifs <;> simp

/-- A step only appends to the history. -/
theorem step_history {P : Type} {l : Launch P} {s t : Config P} {c : Choice} (st : step l s c t) :
    ∀ o ∈ s.history, o ∈ t.history := by
  intro o ho
  cases st with
  | segment => exact List.mem_append_left _ ho
  | fire _ _ events => rw [fireGroup_history events]; exact List.mem_append_left _ ho
  | deliver => exact List.mem_append_left _ ho

/-- **The image never moves back.** Every step of the generated launch keeps each thread's hand
image or moves it forward on the hand chain. -/
theorem handImg_mono {v C N : Nat} {env : Dist.Launch Unit} {σ₀ : DistState}
    {s t : Config (Except String Cursor)} {c : Choice}
    (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) (r tx : Nat) :
    chainPos (handImg N s r tx) ≤ chainPos (handImg N t r tx) := by
  have hh := step_history st
  -- the thread's own cursor is unchanged by another agent's step or a delivery
  have hpc : t.pc (genAgent r tx) = s.pc (genAgent r tx) ∨
      (∃ pc, s.pc (genAgent r tx) = some (.ready pc)) ∨
      (∃ h t' k vs, s.pc (genAgent r tx) = some (.waiting h t' k) ∧
        t.pc (genAgent r tx) = some (.ready (k vs)) ∧
        ∀ x ∈ h :: t', Occurrence.issued (genAgent r tx) x ∈ t.history) := by
    cases st with
    | @segment b pc0 seg mem atPC =>
      by_cases hb : genAgent r tx = b
      · subst hb; exact .inr (.inl ⟨_, atPC⟩)
      · exact .inl (Function.update_of_ne hb _ _)
    | @fire b h t' k final values atPC _ events =>
      by_cases hb : genAgent r tx = b
      · subst hb
        refine .inr (.inr ⟨h, t', k, values, atPC, Function.update_self .., fun x hx => ?_⟩)
        show _ ∈ final.history
        rw [fireGroup_history events]; exact List.mem_append_right _ (List.mem_map.2 ⟨x, hx, rfl⟩)
      · exact .inl (Function.update_of_ne hb _ _)
    | deliver => exact .inl rfl
  unfold handImg handPC
  rcases hpc with he | ⟨pc, hs⟩ | ⟨h, t', k, vs, hs, ht, hiss⟩
  · rw [he]
    split_ifs <;> simp_all [chainPos] <;> first | omega | (exact absurd (hh _ ‹_›) ‹_›)
  · rw [hs]
    split_ifs <;> simp_all [chainPos] <;> first | omega | (exact absurd (hh _ ‹_›) ‹_›)
  · have hR : h = eRel r tx → tokR r tx ∈ t.history := fun he => by
      subst he; exact hiss _ List.mem_cons_self
    rw [hs, ht]
    split_ifs <;> simp_all [chainPos] <;> first | omega | (exact absurd (hh _ ‹_›) ‹_›)


/-- **The per-step image lemma.** Every step of the generated launch moves each thread's hand
image along `k24Next` edges of the hand rank program: it stays, or takes the one edge
`.barrierArrive → .barrierWait` (the `DD:208` release) or `.barrierWait → .done` (the finish), or
the `4 N` clear edges `.zeroCtrl 0 0 →* .barrierArrive` (the release group becoming ready). No
run premise is needed. -/
theorem genK24P_step_image {v C N : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} (hN1 : 0 < N)
    (vv : NotifyVariant) (rr : Fin N) {s t : Config (Except String Cursor)} {c : Choice}
    (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) (r tx : Nat) :
    Relation.ReflTransGen (HandEdge N vv rr) (handImg N s r tx) (handImg N t r tx) :=
  chain_path N hN1 vv rr (handImg_cases N s r tx) (handImg_cases N t r tx) (handImg_mono st r tx)

/-- Over a whole run, each thread's image walks a path of the hand rank program. -/
theorem genK24P_run_image {v C N : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} (hN1 : 0 < N)
    (vv : NotifyVariant) (rr : Fin N) {s f : Config (Except String Cursor)} {sched : Schedule}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N) s sched f) (r tx : Nat) :
    Relation.ReflTransGen (HandEdge N vv rr) (handImg N s r tx) (handImg N f r tx) := by
  induction run with
  | nil => exact .refl
  | cons st _ ih => exact (genK24P_step_image hN1 vv rr st r tx).trans ih

/-! ## Round 11: the 128 thread images of a rank folded into one hand run -/

/-- The hand pc at a chain position. -/
def posPC : Nat → K24PC
  | 0 => .zeroCtrl 0 ⟨0, by decide⟩
  | 1 => .barrierArrive
  | 2 => .barrierWait
  | _ => .done

theorem posPC_chain (n : Nat) : posPC n = .zeroCtrl 0 ⟨0, by decide⟩ ∨ posPC n = .barrierArrive ∨
    posPC n = .barrierWait ∨ posPC n = .done := by
  match n with
  | 0 => simp [posPC]
  | 1 => simp [posPC]
  | 2 => simp [posPC]
  | n + 3 => simp [posPC]

theorem chainPos_posPC (n : Nat) : chainPos (posPC n) = min n 3 := by
  match n with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl
  | n + 3 => show (3 : Nat) = min (n + 3) 3; omega

theorem chainPos_le (p : K24PC) : chainPos p ≤ 3 := by cases p <;> simp [chainPos]

/-- A hand edge never moves back on the chain, and the wait edge ends at chain position 3. -/
theorem edge_mono {N : Nat} {vv : NotifyVariant} {r : Fin N} {p p' : K24PC}
    (he : HandEdge N vv r p p') :
    chainPos p ≤ chainPos p' ∧ (p = .barrierWait → chainPos p' = 3) := by
  obtain ⟨h, t, k, hnx, hk⟩ := he
  rw [← hk []]
  cases p with
  | done => simp [k24Next] at hnx
  | zeroCtrl s slot =>
    simp only [k24Next, VeriTile.Dist.Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
    refine ⟨?_, fun h => by cases h⟩
    (try dsimp only); split_ifs <;> simp [chainPos]
  | _ => simp only [k24Next, VeriTile.Dist.Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx; simp [chainPos]

theorem path_mono {N : Nat} {vv : NotifyVariant} {r : Fin N} {p p' : K24PC}
    (hp : Relation.ReflTransGen (HandEdge N vv r) p p') : chainPos p ≤ chainPos p' := by
  induction hp with
  | refl => exact le_rfl
  | tail _ he ih => exact ih.trans (edge_mono he).1

theorem hand_initial_pc (N : Nat) (vv : NotifyVariant) (σ : DistState) (r : Fin N) :
    ((repairedK24Launch N vv).initial σ).pc (notifyAgent r) = some (.ready (posPC 0)) := by
  simp [Launch.initial, k24Launch, posPC]

/-- A rank agent at chain position `≥ 2` has made its hand arrival. -/
theorem hand_arrived {N : Nat} {vv : NotifyVariant} {σ : DistState} {g : Config K24PC}
    (hinv : VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.K24Inv N vv Bool.false σ g)
    (r : Fin N) {q : K24PC} (hq : g.pc (notifyAgent r) = some (.ready q)) (h2 : 2 ≤ chainPos q) :
    1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
  obtain ⟨opc, hpc, hbar⟩ := hinv.2.2.2.1 r
  rw [arrivals_of_expectedTwoRoundBar N vv.barrierExitMode (notifyAgent r) hbar]
  cases opc with
  | none => rw [hq] at hpc
  | some q' =>
    obtain ⟨-, h1 | ⟨_, _, -, h1⟩⟩ := hpc <;> rw [hq] at h1
    · simp only [Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at h1
      subst h1
      revert h2
      cases q <;> simp [chainPos, k24BarStage]
    · cases h1

/-- **One hand edge as a hand run** (two steps of the rank agent). The wait edge needs every rank
at chain position `≥ 2` (all hand arrivals made). -/
theorem hand_edge_run {N : Nat} {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true)
    {σ : DistState} {sched : Schedule} {g : Config K24PC}
    (run : Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) sched g)
    (r : Fin N) {p p' : K24PC} (he : HandEdge N vv r p p')
    (hat : g.pc (notifyAgent r) = some (.ready p))
    (hW : p = .barrierWait → ∀ r' : Fin N, ∃ q, g.pc (notifyAgent r') = some (.ready q) ∧
      2 ≤ chainPos q) :
    ∃ g', Run (repairedK24Launch N vv) g [.agent (notifyAgent r), .agent (notifyAgent r)] g' ∧
      g'.pc (notifyAgent r) = some (.ready p') ∧
      ∀ r' : Fin N, r' ≠ r → g'.pc (notifyAgent r') = g.pc (notifyAgent r') := by
  classical
  have sl := k24_singleton N vv Bool.false
  obtain ⟨h, t, k, hnx, hk⟩ := he
  have hnx' : ((repairedK24Launch N vv).program (notifyAgent r)).next p g.mem = .emitGroup h t k := by
    simpa [k24Launch] using hnx
  have ht : t = [] := (sl.singleton _ _ _ _ _ _ hnx').2.1
  subst ht
  obtain ⟨s1, st1, hat1, htr, hpend1, hoth1⟩ : ∃ s1 : Config K24PC,
      step (repairedK24Launch N vv) g (.agent (notifyAgent r)) s1 ∧
      s1.pc (notifyAgent r) = some (.waiting h [] k) ∧ s1.trace = g.trace ∧ s1.pending = g.pending ∧
      ∀ a, a ≠ notifyAgent r → s1.pc a = g.pc a :=
    ⟨_, sl.step_segment run hat, by simp [hnx', VeriTile.Dist.Next.cursor],
      by simp [Machine.trace, Occurrence.event?], rfl, fun a ha => by simp [ha]⟩
  have run1 := Run.trans run (.cons st1 (.nil _))
  have hacc : h.event.AccessibleBy (repairedK24Launch N vv).symm h.actor := by
    cases p with
    | zeroCtrl _ _ =>
      simp only [k24Next, VeriTile.Dist.Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
      intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
      rw [AccessibleAt, ctrlAddr_space]; exact ⟨trivial, Or.inr hsym⟩
    | barrierArrive =>
      simp only [k24Next, VeriTile.Dist.Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
      intro _ _ _ hm; simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm
    | barrierWait =>
      simp only [k24Next, VeriTile.Dist.Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
      intro _ _ _ hm; simp [Event.accesses, notifyBarrierCounter] at hm
    | peerProbe =>
      simp only [k24Next, VeriTile.Dist.Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
      intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
      exact ⟨trivial, Or.inr hsym⟩
    | done => simp [k24Next] at hnx
  have hex : ∃ mem val, Fire (repairedK24Launch N vv) s1.toMachine
      h mem s1.pending val := by
    cases p with
    | zeroCtrl _ _ =>
      simp only [k24Next, VeriTile.Dist.Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
      exact ⟨_, _, Fire.store _ _ _ _⟩
    | barrierArrive =>
      simp only [k24Next, VeriTile.Dist.Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
      exact ⟨_, _, Fire.bump _ _ _ (fun _ => rfl)⟩
    | barrierWait =>
      simp only [k24Next, VeriTile.Dist.Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
      obtain hall := hW rfl
      have hinv := VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.k24Inv_of_run N vv Bool.false σ run
      have hsum := counterValue_eq_sum_arrivals (init := (repairedK24Launch N vv).initialCount)
        (c := notifyBarrierCounter) (members := notifyRoster N) (notifyRoster_nodup N)
        (tr := g.trace) (fun x hx b hb hc => by
          obtain ⟨r, hr⟩ := hinv.2.1 x hx
          have hb_eq := (hinv.2.2.1 x hx).1 b hb (hc ▸ trivial)
          exact ⟨hr ▸ mem_notifyRoster r, by rw [hb_eq], by rw [hb_eq]⟩)
      have hge : 1 * N ≤ Counter.value (repairedK24Launch N vv).initialCount g.trace notifyBarrierCounter := by
        rw [hsum, show (repairedK24Launch N vv).initialCount notifyBarrierCounter = 0 from rfl, Nat.zero_add]
        have h1 := sum_ge_mul_length (members := notifyRoster N)
          (f := fun z => Trace.arrivals g.trace z notifyBarrierCounter) (k := 1)
          (fun z hz => by
            obtain ⟨r', rfl⟩ := of_mem_notifyRoster hz
            obtain ⟨q, hq, h2⟩ := hall r'
            exact hand_arrived hinv r' hq h2)
        rw [notifyRoster_length] at h1; exact h1
      refine ⟨_, _, Fire.wait _ notifyBarrierCounter .ge (1 * N) vv.barrierExitMode _ rfl ?_⟩
      rw [htr]; exact hge
    | peerProbe =>
      simp only [k24Next, VeriTile.Dist.Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
      exact ⟨_, _, Fire.load _ _ _⟩
    | done => simp [k24Next] at hnx
  obtain ⟨mem, val, hfire⟩ := hex
  have st2 := sl.step_fire_singleton run1 hat1 hacc hfire
  refine ⟨_, .cons st1 (.cons st2 (.nil _)), ?_, fun r' hr' => ?_⟩
  · simp [hk]
  · have hne : notifyAgent r' ≠ notifyAgent r := fun e => hr' (notifyAgent_injective e)
    simp [Function.update_of_ne hne, hoth1 _ hne]

/-- **A hand path as a hand run.** Along a path of hand edges the rank agent moves and every other
rank agent stays; a path that ends at chain position 3 needs every other rank at `≥ 2`. -/
theorem hand_path_run {N : Nat} {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true)
    {σ : DistState} (r : Fin N) {p p' : K24PC}
    (hpath : Relation.ReflTransGen (HandEdge N vv r) p p') :
    ∀ {sched : Schedule} {g : Config K24PC},
      Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) sched g →
      g.pc (notifyAgent r) = some (.ready p) →
      (3 ≤ chainPos p' → ∀ r' : Fin N, r' ≠ r → ∃ q, g.pc (notifyAgent r') = some (.ready q) ∧
        2 ≤ chainPos q) →
      ∃ xs g', Run (repairedK24Launch N vv) g xs g' ∧ g'.pc (notifyAgent r) = some (.ready p') ∧
        ∀ r' : Fin N, r' ≠ r → g'.pc (notifyAgent r') = g.pc (notifyAgent r') := by
  induction hpath using Relation.ReflTransGen.head_induction_on with
  | refl => intro sched g _ hat _; exact ⟨[], g, .nil _, hat, fun _ _ => rfl⟩
  | head he rest ih =>
    intro sched g run hat hQ
    obtain ⟨g1, run1, hat1, hoth1⟩ := hand_edge_run hsym run r he hat (fun hp r' => by
      by_cases hr : r' = r
      · rw [hp] at hat; rw [hr]; exact ⟨_, hat, by simp [chainPos]⟩
      · exact hQ (by have := (edge_mono he).2 hp; have := path_mono rest; omega) r' hr)
    obtain ⟨xs, g2, run2, hat2, hoth2⟩ := ih (Run.trans run run1) hat1
      (fun h3 r' hr' => by rw [hoth1 r' hr']; exact hQ h3 r' hr')
    exact ⟨_, g2, Run.trans run1 run2, hat2, fun r' hr' => (hoth2 r' hr').trans (hoth1 r' hr')⟩

/-- Move one rank from chain position `a` to `b ≥ a`; reaching 3 needs the other ranks at `≥ 2`. -/
theorem hand_move {N : Nat} {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true)
    {σ : DistState} {A : Fin N → Nat} {sched : Schedule} {g : Config K24PC}
    (run : Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) sched g)
    (hg : ∀ r, g.pc (notifyAgent r) = some (.ready (posPC (A r)))) (rm : Fin N) (b : Nat)
    (hab : A rm ≤ b) (h3 : 3 ≤ b → ∀ r', r' ≠ rm → 2 ≤ A r') :
    ∃ xs g', Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g' ∧
      ∀ r, g'.pc (notifyAgent r) = some (.ready (posPC (if r = rm then b else A r))) := by
  have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) rm.isLt
  have hpath := chain_path N hN vv rm (posPC_chain (A rm)) (posPC_chain b)
    (by rw [chainPos_posPC, chainPos_posPC]; omega)
  obtain ⟨xs, g', run', hat, hoth⟩ := hand_path_run hsym rm hpath run (hg rm) (fun hb r' hr' =>
    ⟨_, hg r', by rw [chainPos_posPC] at hb ⊢; have := h3 (by omega) r' hr'; omega⟩)
  refine ⟨_, g', Run.trans run run', fun r => ?_⟩
  by_cases hr : r = rm
  · subst hr; simpa using hat
  · simp only [hr, if_false]; rw [hoth r hr]; exact hg r

/-- **Every chain assignment is reached by a hand run**, provided a rank at chain position 3
has every rank at `≥ 2`. -/
theorem hand_targets {N : Nat} {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true)
    (σ : DistState) (T : Fin N → Nat) (hdone : ∀ r, 3 ≤ T r → ∀ r', 2 ≤ T r') :
    ∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g ∧
      ∀ r, g.pc (notifyAgent r) = some (.ready (posPC (T r))) := by
  -- phase 1: every rank to `min (T r) 2` (no wait)
  have P1 : ∀ m, ∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g ∧
      ∀ r : Fin N, g.pc (notifyAgent r) = some (.ready (posPC (if r.val < m then min (T r) 2 else 0))) := by
    intro m
    induction m with
    | zero => exact ⟨[], _, .nil _, fun r => by simpa using hand_initial_pc N vv σ r⟩
    | succ m ih =>
      obtain ⟨xs, g, run, hg⟩ := ih
      by_cases hm : m < N
      · obtain ⟨xs', g', run', hg'⟩ := hand_move hsym run hg ⟨m, hm⟩ (min (T ⟨m, hm⟩) 2)
          (by (try dsimp only); split_ifs <;> omega) (fun h => absurd h (by omega))
        refine ⟨xs', g', run', fun r => ?_⟩
        rw [hg' r]
        by_cases hr : r = ⟨m, hm⟩
        · subst hr; simp
        · have hv : r.val ≠ m := fun e => hr (Fin.ext e)
          simp only [hr, if_false]
          by_cases h1 : r.val < m
          · simp [h1, show r.val < m + 1 by omega]
          · simp [h1, show ¬ r.val < m + 1 by omega]
      · refine ⟨xs, g, run, fun r => ?_⟩
        rw [hg r]
        simp [show r.val < m by omega, show r.val < m + 1 by omega]
  -- phase 2: every rank from `min (T r) 2` to `T r`
  have P2 : ∀ m, ∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g ∧
      ∀ r : Fin N, g.pc (notifyAgent r) = some (.ready (posPC (if r.val < m then T r else min (T r) 2))) := by
    intro m
    induction m with
    | zero =>
      obtain ⟨xs, g, run, hg⟩ := P1 N
      exact ⟨xs, g, run, fun r => by simpa [r.isLt] using hg r⟩
    | succ m ih =>
      obtain ⟨xs, g, run, hg⟩ := ih
      by_cases hm : m < N
      · obtain ⟨xs', g', run', hg'⟩ := hand_move hsym run hg ⟨m, hm⟩ (T ⟨m, hm⟩)
          (by (try dsimp only); split_ifs <;> omega) (fun h r' _ => by
            have := hdone ⟨m, hm⟩ h r'
            split_ifs <;> omega)
        refine ⟨xs', g', run', fun r => ?_⟩
        rw [hg' r]
        by_cases hr : r = ⟨m, hm⟩
        · subst hr; simp
        · have hv : r.val ≠ m := fun e => hr (Fin.ext e)
          simp only [hr, if_false]
          by_cases h1 : r.val < m
          · simp [h1, show r.val < m + 1 by omega]
          · simp [h1, show ¬ r.val < m + 1 by omega]
      · refine ⟨xs, g, run, fun r => ?_⟩
        rw [hg r]
        simp [show r.val < m by omega, show r.val < m + 1 by omega]
  obtain ⟨xs, g, run, hg⟩ := P2 N
  exact ⟨xs, g, run, fun r => by simpa [r.isLt] using hg r⟩


/-! The generated side: a thread with no cursor has fired its `DD:208` return. -/

theorem stageE_ready7 {v C N r tx : Nat} {σ₀ : DistState} {pc : Except String Cursor}
    (hs : StageE v C N r tx σ₀ (.ready pc) (rd N tx + 2)) : ∃ e, pc = .error e := by
  generalize hc0 : (VeriTile.Dist.Cursor.ready pc : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at hs
  generalize hn : rd N tx + 2 = n at hs
  cases hs with
  | err => cases hc0; exact ⟨_, rfl⟩
  | _ => first | omega | (simp only [rd, sd] at hn; split_ifs at hn <;> omega) | (cases hc0)

theorem stageE_wait7 {v C N r tx : Nat} {σ₀ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : StageE v C N r tx σ₀ (.waiting h t k) (rd N tx + 2)) : h = eWait2 N r tx := by
  generalize hc0 : (VeriTile.Dist.Cursor.waiting h t k : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at hs
  generalize hn : rd N tx + 2 = n at hs
  cases hs with
  | wait2 => cases hc0; rfl
  | _ => first | omega | (simp only [rd, sd] at hn; split_ifs at hn <;> omega) | (cases hc0)

theorem winv_step (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {pre : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (hrun : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre s)
    (hW : ∀ r tx, r < N → tx < 128 → rd N tx + 3 ≤ cnt (genAgent r tx) pre → tokW N r tx ∈ s.history)
    (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) :
    ∀ r tx, r < N → tx < 128 → rd N tx + 3 ≤ cnt (genAgent r tx) (pre ++ [c]) → tokW N r tx ∈ t.history := by
  have hE := genK24P_run_einv v env hN hσ hcount hrun
  intro r tx hr htx h8
  have hh := step_history st
  rw [cnt_snoc] at h8
  by_cases hc : c = .agent (genAgent r tx)
  · rw [if_pos hc] at h8
    by_cases h7 : rd N tx + 3 ≤ cnt (genAgent r tx) pre
    · exact hh _ (hW r tx hr htx h7)
    have h7' : cnt (genAgent r tx) pre = rd N tx + 2 := by omega
    obtain ⟨e1, -, -⟩ := hE r tx hr htx
    subst hc
    have hprog : (genK24NLaunch (plan128 v) env σ₀ C N).program (genAgent r tx) = prog v C N r tx :=
      genK24P_program _ env σ₀ hr htx
    cases st with
    | segment atPC code owner access success =>
      have hst := e1 _ atPC
      rw [h7'] at hst
      obtain ⟨e, rfl⟩ := stageE_ready7 hst
      subst code; rw [hprog] at success
      simp [prog, progP, Nested.program] at success
    | fire atPC owned events =>
      have hst := e1 _ atPC
      rw [h7'] at hst
      have he := stageE_wait7 hst
      subst he
      show Occurrence.issued (genAgent r tx) (eWait2 N r tx) ∈ _
      rw [fireGroup_history events]
      exact List.mem_append_right _ (List.mem_map.2 ⟨_, List.mem_cons_self, rfl⟩)
  · rw [if_neg hc] at h8
    exact hh _ (hW r tx hr htx (by omega))

/-- **The `DD:208` return invariant.** In every run, a thread past depth `rd + 2` has issued its
`DD:208` return (`tokW`). -/
theorem genK24P_run_winv (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    ∀ r tx, r < N → tx < 128 → rd N tx + 3 ≤ cnt (genAgent r tx) sched → tokW N r tx ∈ f.history := by
  suffices ∀ pre s, Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre s →
      (∀ r tx, r < N → tx < 128 → rd N tx + 3 ≤ cnt (genAgent r tx) pre → tokW N r tx ∈ s.history) →
      ∀ {sched f}, Run (genK24NLaunch (plan128 v) env σ₀ C N) s sched f →
        ∀ r tx, r < N → tx < 128 → rd N tx + 3 ≤ cnt (genAgent r tx) (pre ++ sched) → tokW N r tx ∈ f.history by
    simpa using this [] _ (.nil _) (fun r tx _ _ h => by simp [cnt] at h) run
  intro pre s hpre hW sched f run
  induction run generalizing pre with
  | nil => simpa using hW
  | cons st _ ih =>
    have := ih (pre ++ [_]) (run_snoc hpre st) (winv_step v env hN hσ hcount hpre hW st)
    simpa using this

/-- A thread of a run with no cursor has fired its `DD:208` return. -/
theorem genK24P_done_tokW (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hnone : f.pc (genAgent r tx) = none) :
    tokW N r tx ∈ f.history := by
  have h1 := (genK24P_run_einv v env hN hσ hcount run r tx hr htx).2.1 hnone
  have : rd N tx + 4 ≤ sd N tx := by unfold rd sd; split <;> omega
  exact genK24P_run_winv v env hN hσ hcount run r tx hr htx (by omega)

/-! The fold of a rank's 128 thread images. -/

/-- **The folded image of rank `r`**: the least chain position of its 128 thread images. -/
noncomputable def rankPos (N : Nat) (s : Config (Except String Cursor)) (r : Nat) : Nat :=
  (Finset.range 128).inf' ⟨0, by simp⟩ fun tx => chainPos (handImg N s r tx)

theorem rankPos_le (N : Nat) (s : Config (Except String Cursor)) (r : Nat) {tx : Nat}
    (htx : tx < 128) : rankPos N s r ≤ chainPos (handImg N s r tx) :=
  Finset.inf'_le _ (Finset.mem_range.2 htx)

theorem le_rankPos {N : Nat} {s : Config (Except String Cursor)} {r n : Nat}
    (h : ∀ tx, tx < 128 → n ≤ chainPos (handImg N s r tx)) : n ≤ rankPos N s r :=
  Finset.le_inf' _ _ fun tx htx => h tx (Finset.mem_range.1 htx)

theorem img3_none {N : Nat} {s : Config (Except String Cursor)} {r tx : Nat}
    (h : 3 ≤ chainPos (handImg N s r tx)) : s.pc (genAgent r tx) = none := by
  unfold handImg handPC at h
  split_ifs at h with h1 <;> first | exact h1 | simp [chainPos] at h

theorem img_ge2 {N : Nat} {s : Config (Except String Cursor)} {r tx : Nat}
    (h : tokR r tx ∈ s.history) : 2 ≤ chainPos (handImg N s r tx) := by
  unfold handImg handPC; split_ifs <;> simp_all [chainPos]

/-- **The step-to-run map onto the hand model** (unsigned) (under `K24CounterInit`). For every state
of every run of the generated launch there is a run of `repairedK24Launch` in which the agent of
each rank `r` is ready at the folded image `posPC (rankPos N f r)` of its 128 threads. -/
theorem genK24P_fold (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N))
    {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) (σ' : DistState) :
    ∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ') xs g ∧
      ∀ r : Fin N, g.pc (notifyAgent r) = some (.ready (posPC (rankPos N f r.val))) := by
  refine hand_targets hsym σ' (fun r => rankPos N f r.val) (fun r h3 r' => ?_)
  have hn := img3_none (le_trans h3 (rankPos_le N f r.val (tx := 0) (by decide)))
  have hWt := genK24P_done_tokW v env hN hσ hcount run r.isLt (by decide : 0 < 128) hn
  have hall := genK24P_hand_wait v env hN hσ hcount hinit run r.isLt (by decide : 0 < 128) hWt
  exact le_rankPos fun tx htx => img_ge2 (hall r'.val tx r'.isLt htx).1

/-- Every step of the generated launch moves each folded rank image along hand edges. -/
theorem genK24P_rank_step_image {v C N : Nat} {env : Dist.Launch Unit} {σ₀ : DistState}
    (hN1 : 0 < N) (vv : NotifyVariant) (rr : Fin N) {s t : Config (Except String Cursor)}
    {c : Choice} (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) (r : Nat) :
    Relation.ReflTransGen (HandEdge N vv rr) (posPC (rankPos N s r)) (posPC (rankPos N t r)) :=
  chain_path N hN1 vv rr (posPC_chain _) (posPC_chain _) (by
    rw [chainPos_posPC, chainPos_posPC]
    have : rankPos N s r ≤ rankPos N t r :=
      le_rankPos fun tx htx => (rankPos_le N s r htx).trans (handImg_mono st r tx)
    omega)

/-- **`Completes` across the fold** (under pieces 1 and 2, `K24SignalSymm`, `K24CounterInit` and
`N ≤ 128`). The completing race-free run of the generated launch (`genK24P_completes`) folds to a
run of `repairedK24Launch` with every rank agent at `.done`, and that hand run continues to a
complete race-free hand state (the hand-model `k24_canCompleteFromEveryPrefix` and
`repairedK24_drf`). -/
theorem genK24P_completes_fold (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (hsig : K24SignalSymm env) (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N))
    (σ' : DistState) :
    ∃ sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
        ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f ∧ Complete f ∧
      ¬ DataRace (genK24NLaunch (plan128 v) env σ₀ C N) f.history ∧
      (∀ r, r < N → rankPos N f r = 3) ∧
      ∃ xs g, Run (repairedK24Launch N repairedNotifyVariant)
          ((repairedK24Launch N repairedNotifyVariant).initial σ') xs g ∧
        (∀ r : Fin N, g.pc (notifyAgent r) = some (.ready .done)) ∧
        ∃ rest g', Run (repairedK24Launch N repairedNotifyVariant) g rest g' ∧ Complete g' ∧
          ¬ DataRace (repairedK24Launch N repairedNotifyVariant) g'.history := by
  obtain ⟨sched, f, run, hc, hdr⟩ := genK24P_completes v env hN hσ hcount hN128 h1 h2 hsig
  have h3 : ∀ r, r < N → rankPos N f r = 3 := fun r _ =>
    le_antisymm ((rankPos_le N f r (tx := 0) (by decide)).trans (chainPos_le _))
      (le_rankPos fun tx _ => by
        have hn : f.pc (genAgent r tx) = none := hc.1 _
        simp [handImg, handPC, hn, chainPos])
  obtain ⟨xs, g, hrun, hg⟩ :=
    genK24P_fold v env hN hσ hcount hinit (vv := repairedNotifyVariant) rfl run σ'
  have hg' : ∀ r : Fin N, g.pc (notifyAgent r) = some (.ready .done) := fun r => by
    rw [hg r, h3 r.val r.isLt]; rfl
  obtain ⟨rest, g', hrest, hcomp⟩ :=
    k24_canCompleteFromEveryPrefix N repairedNotifyVariant Bool.false rfl σ' xs g hrun
  exact ⟨sched, f, run, hc, hdr, h3, xs, g, hrun, hg', rest, g', hrest, hcomp,
    repairedK24_drf N σ' (xs ++ rest) g' (Run.trans hrun hrest)⟩

/-! ## Round 11: `localNext` -/

theorem sameLocal_symm' {a : Agent} {σ τ : DistState} (h : DistState.SameLocal a σ τ) :
    DistState.SameLocal a τ σ := by
  unfold DistState.SameLocal at *
  rw [← h]

/-- **`localNext` of the nested-site program** (`Nested.next_determine_lib`, with the failing walk
failing in every state that agrees on its reads). -/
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
        show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= _).toOption.getD VeriTile.Dist.Next.finish =
          ((Nested.walk ctx layout p lib).run (p.frame τ) >>= _).toOption.getD VeriTile.Dist.Next.finish
        rw [hr, hτr]; rfl

theorem genThreadsP_some {C N : Nat} {a : Agent} {args : ScaleArgs}
    (h : genThreadsP C N a = some args) : ∃ r tx, args = genArgsP C N r tx := by
  unfold genThreadsP at h
  split at h
  · split_ifs at h
    exact ⟨_, _, (Option.some.inj h).symm⟩
  · cases h

/-- **The `localNext` field of `SoundLaunch`** for the generated launch, for every fill plan: each
agent's next event depends only on its segment's reads and its local state. -/
theorem genK24P_localNext (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N : Nat) : ∀ a, ((genK24NLaunch plan env σ₀ C N).program a).NextLocal := by
  intro a
  simp only [genK24NLaunch, Nested.threadLaunch]
  split
  · rename_i args hargs
    split
    · obtain ⟨r, tx, rfl⟩ := genThreadsP_some hargs
      exact nested_nextLocal (contractsSoundAt_threadLibraryAt _ plan) (thread_allocsScoped _ _ _) _
    · intro _ _ _ _ _; rfl
  · intro _ _ _ _ _; rfl

/-! ## Round 11: `rosters` -/

/-- The group a thread fires at the waiting stage of depth `n` (empty at every other depth). -/
def grp (N r tx n : Nat) : List Emission :=
  if n = 1 then [eArr r tx] else if n = 3 then [eWait1 N r tx]
  else if tx < N ∧ n = 5 then [xRel N r tx] else if n = rd N tx then [eRel r tx]
  else if n = rd N tx + 2 then [eWait2 N r tx] else if tx < N ∧ n = rd N tx + 4 then [eLd r tx]
  else if n = sd N tx then [eSync r tx (2 * 0)] else if n = sd N tx + 2 then [eSync r tx (2 * 0 + 1)]
  else []

/-- The own trace of a thread after `d` steps. -/
def ownL (N r tx d : Nat) : Trace :=
  ((List.range d).flatMap (grp N r tx)).map fun x => (x.actor, x.event)

theorem ownL_succ (N r tx d : Nat) :
    ownL N r tx (d + 1) = ownL N r tx d ++ (grp N r tx d).map fun x => (x.actor, x.event) := by
  simp [ownL, List.range_succ, List.flatMap_append]

theorem grp_actor {N r tx n : Nat} : ∀ x ∈ grp N r tx n, x.actor = genAgent r tx := by
  unfold grp; split_ifs <;> simp [eArr, eWait1, eRel, xRel, eWait2, eLd, eSync]

theorem grp_ready {v C N r tx : Nat} {σ₀ : DistState} {q : Cursor} {d : Nat}
    (hs : StageE v C N r tx σ₀ (.ready (.ok q)) d) : grp N r tx d = [] := by
  generalize hc0 : (VeriTile.Dist.Cursor.ready (.ok q) : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at hs
  cases hs <;> first | (cases hc0; done) |
    (by_cases htn : tx < N <;> simp [grp, sd, rd, htn])

theorem grp_wait {v C N r tx : Nat} {σ₀ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor} {d : Nat}
    (hs : StageE v C N r tx σ₀ (.waiting h t k) d) : h :: t = grp N r tx d := by
  generalize hc0 : (VeriTile.Dist.Cursor.waiting h t k : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at hs
  cases hs <;> first | (cases hc0; done) |
    (cases hc0; by_cases htn : tx < N <;> first | (simp [grp, sd, rd, htn]; done) | omega)

/-- The own-trace invariant: each thread's entries of the trace are its own trace after its
number of steps, and every entry is a generated thread's. -/
def OInv (N : Nat) (pre : Schedule) (s : Config (Except String Cursor)) : Prop :=
  (∀ r tx, r < N → tx < 128 →
    s.trace.filter (fun y => decide (y.1 = genAgent r tx)) = ownL N r tx (cnt (genAgent r tx) pre)) ∧
  ∀ y ∈ s.trace, ∃ r tx, r < N ∧ tx < 128 ∧ y.1 = genAgent r tx

theorem oinv_step (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {pre : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (hrun : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre s)
    (hO : OInv N pre s) (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) :
    OInv N (pre ++ [c]) t := by
  have hE := genK24P_run_einv v env hN hσ hcount hrun
  obtain ⟨hpend, hag, -⟩ := genK24P_run_inv v env hN hσ hcount hrun
  obtain ⟨hO1, hO2⟩ := hO
  cases st with
  | segment atPC code owner access success =>
    rename_i b pc seg mem
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hag _ _ atPC
    have htr : (s.history ++ [Occurrence.segment (genAgent rb tb) (seg.reads s.mem)
        (seg.writes s.mem)]).filterMap Occurrence.event? = s.trace := by
      simp [Machine.trace, Occurrence.event?]
    refine ⟨fun r tx hr htx => ?_, fun y hy => hO2 y (by rw [← htr]; exact hy)⟩
    show (List.filterMap Occurrence.event? _).filter _ = _
    rw [htr, cnt_snoc, hO1 r tx hr htx]
    by_cases hab : genAgent r tx = genAgent rb tb
    · obtain ⟨rfl, rfl⟩ := genAgent_inj hab
      have hst := (hE r tx hr htx).1 _ atPC
      cases pc with
      | error e =>
        have hprog : (genK24NLaunch (plan128 v) env σ₀ C N).program (genAgent r tx) = prog v C N r tx :=
          genK24P_program _ env σ₀ hr htx
        subst code; rw [hprog] at success
        simp [prog, progP, Nested.program] at success
      | ok q => simp [ownL_succ, grp_ready hst]
    · simp [Ne.symm hab]
  | fire atPC owned events =>
    rename_i b h t' k final values
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hag _ _ atPC
    have hgb := grp_wait ((hE rb tb hrb htb).1 _ atPC)
    have htr : final.trace = s.trace ++ (h :: t').map fun x => (x.actor, x.event) := by
      simp [Machine.trace, fireGroup_history events, List.filterMap_map, Occurrence.event?]
    have hact : ∀ x ∈ h :: t', x.actor = genAgent rb tb := by rw [hgb]; exact grp_actor
    refine ⟨fun r tx hr htx => ?_, fun y hy => ?_⟩
    · show final.trace.filter _ = _
      rw [htr, List.filter_append, hO1 r tx hr htx, cnt_snoc]
      by_cases hab : genAgent r tx = genAgent rb tb
      · obtain ⟨rfl, rfl⟩ := genAgent_inj hab
        rw [if_pos rfl, ownL_succ, ← hgb, List.filter_eq_self.2]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx]
      · rw [if_neg (fun e => hab (Choice.agent.inj e).symm), Nat.add_zero, List.filter_eq_nil_iff.2, List.append_nil]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, Ne.symm hab]
    · change y ∈ final.trace at hy
      rw [htr, List.mem_append] at hy
      rcases hy with hy | hy
      · exact hO2 y hy
      · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        exact ⟨rb, tb, hrb, htb, hact x hx⟩
  | deliver outstanding =>
    rw [hpend] at outstanding; simp at outstanding

theorem genK24P_run_oinv (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) : OInv N sched f := by
  suffices ∀ pre s, Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre s → OInv N pre s →
      ∀ {sched f}, Run (genK24NLaunch (plan128 v) env σ₀ C N) s sched f → OInv N (pre ++ sched) f by
    simpa using this [] _ (.nil _) ⟨fun r tx _ _ => by simp [Launch.initial, Machine.trace, ownL, cnt],
      fun y hy => by simp [Launch.initial, Machine.trace] at hy⟩ run
  intro pre s hpre hO sched f run
  induction run generalizing pre with
  | nil => simpa using hO
  | cons st _ ih =>
    have := ih (pre ++ [_]) (run_snoc hpre st) (oinv_step v env hN hσ hcount hpre hO st)
    simpa using this

theorem grp_late {N r tx n : Nat} (hn : 16 ≤ n) : grp N r tx n = [] := by
  have : sd N tx ≤ 13 := by unfold sd; split <;> omega
  have : rd N tx ≤ 7 := by unfold rd; split <;> omega
  unfold grp; split_ifs <;> first | omega | rfl

/-- The full own trace, written out (restated for #2804 F21: the word release is its own
group before the release arrival). -/
theorem ownL16_eq (N r tx : Nat) : ownL N r tx 16 =
    ([eArr r tx, eWait1 N r tx] ++ (if tx < N then [xRel N r tx] else []) ++
      [eRel r tx, eWait2 N r tx] ++
      (if tx < N then [eLd r tx] else []) ++ [eSync r tx (2 * 0), eSync r tx (2 * 0 + 1)]).map
      fun x => (x.actor, x.event) := by
  unfold ownL
  by_cases htn : tx < N
  · have hsd : sd N tx = 13 := by simp [sd, htn]
    have hrd : rd N tx = 7 := by simp [rd, htn]
    simp [List.range_succ, grp, hsd, hrd, htn]
  · have hsd : sd N tx = 9 := by simp [sd, htn]
    have hrd : rd N tx = 5 := by simp [rd, htn]
    simp [List.range_succ, grp, hsd, hrd, htn]

theorem ownL_prefix (N r tx d : Nat) : ownL N r tx d <+: ownL N r tx 16 := by
  have hp : ∀ d m, ownL N r tx d <+: ownL N r tx (d + m) := by
    intro d m
    induction m with
    | zero => exact List.prefix_refl _
    | succ m ih => rw [← Nat.add_assoc, ownL_succ]; exact ih.trans (List.prefix_append _ _)
  have he : ∀ m, ownL N r tx (16 + m) = ownL N r tx 16 := by
    intro m
    induction m with
    | zero => rfl
    | succ m ih => rw [← Nat.add_assoc, ownL_succ, grp_late (by omega), ih]; simp
  by_cases hd : d ≤ 16
  · have := hp d (16 - d); rwa [show d + (16 - d) = 16 by omega] at this
  · have := he (d - 16); rw [show 16 + (d - 16) = d by omega] at this; rw [this]

/-- **The roster premise** (`env.roster`, tier B, with the owner): the rendezvous counter of the
`DD:208` barrier has the `128 N` generated threads as its roster, the block phase object of each
rank's CTA has its 128 threads, and both start at `0`. -/
def K24Roster {P : Type} (N : Nat) (l : Launch P) : Prop :=
  (∃ L, l.roster (BlocksCut.counter 0) = some L ∧ L.Nodup ∧ L.length = 128 * N ∧
    ∀ r tx, r < N → tx < 128 → genAgent r tx ∈ L) ∧
  ∀ r, r < N → ∃ L, l.roster (SyncCut.phaseObject ⟨r, [0]⟩ 128) = some L ∧ L.Nodup ∧
    L.length = 128 ∧ l.initialCount (SyncCut.phaseObject ⟨r, [0]⟩ 128) = 0 ∧
    ∀ tx, tx < 128 → genAgent r tx ∈ L

theorem own_disc {P : Type} {l : Launch P} {N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K24Roster N l) (hinit : l.initialCount (BlocksCut.counter 0) = 0) :
    RosterDiscipline l (ownL N r tx 16) := by
  obtain ⟨⟨L0, h0, l0, n0, m0⟩, hph⟩ := hro
  obtain ⟨L1, h1, l1, n1, i1, m1⟩ := hph r hr
  have a0 := m0 r tx hr htx
  have a1 := m1 tx htx
  rw [ownL16_eq]
  by_cases htn : tx < N
  all_goals
    simp only [htn, if_true, if_false, List.map, List.cons_append, List.nil_append,
      List.append_nil]
    apply RosterDiscipline.of_entries
    intro i hi c hc
    simp at hi
    interval_cases i
  all_goals
    simp [eArr, eWait1, eRel, xRel, eWait2, eLd, eSync, SyncCut.half, BlocksCut.wordRelease,
      Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, SyncCut.phaseObject, Counter.IsBarrier]


/-- **The `rosters` field of `SoundLaunch`** for the generated launch, under the named roster
premise `K24Roster` (`env.roster`, tier B; it also fixes the start value `0` of each rank's
block phase object) and `K24CounterInit` (the rendezvous counter `BlocksCut.counter 0` starts at
`0`). -/
theorem genK24P_rosters (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hro : K24Roster N (genK24NLaunch (plan128 v) env σ₀ C N))
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N)) :
    ∀ σ sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f →
      RosterDiscipline (genK24NLaunch (plan128 v) env σ₀ C N) f.trace := by
  intro σ sched f run
  obtain ⟨hO1, hO2⟩ := genK24P_run_oinv v env hN hσ hcount run
  apply RosterDiscipline.of_actors
  intro x
  by_cases hx : ∃ r tx, r < N ∧ tx < 128 ∧ x = genAgent r tx
  · obtain ⟨r, tx, hr, htx, rfl⟩ := hx
    rw [hO1 r tx hr htx]
    exact (own_disc hr htx hro hinit).of_prefix (ownL_prefix N r tx _)
  · have hnil : f.trace.filter (fun y => decide (y.1 = x)) = [] :=
      List.filter_eq_nil_iff.2 fun y hy => by
        obtain ⟨r, tx, hr, htx, he⟩ := hO2 y hy
        simp only [decide_eq_true_eq]
        intro hyx
        exact hx ⟨r, tx, hr, htx, by rw [← hyx]; exact he⟩
    rw [hnil]
    exact RosterDiscipline.of_quiet (by simp)

/-! ## Round 12: the scoped `footprints` field at reachable cursors -/

/-- Every ready stage, including the error state of a refused load, has a segment with sound
footprints. -/
theorem stage_footprints {v C N r tx : Nat} {σ₀ : DistState} {pc : Except String Cursor}
    (h : Stage v C N r tx σ₀ (.ready pc)) : ((prog v C N r tx).segment pc).FootprintSound := by
  cases pc with
  | error e => constructor <;> simp [prog, progP, Nested.program]
  | ok q => exact (stage_segOwn h).2.1

/-- **The `footprints` field at every reachable cursor.** For every agent and every cursor the
agent reaches from its start, the segment of `genK24NLaunch` at that cursor has sound
footprints. The scoped cursors go through `Nested.program_sound_lib` (the per-thread form of
`Nested.threadLaunchAt_footprints`), with the names scoped along `SegOwn`; the cursors with no
statement go through `segFS_nil`. -/
theorem genK24P_footprints_reach (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {a : Agent}
    {pc : Except String Cursor} (h : PCReach (genK24NLaunch (plan128 v) env σ₀ C N) a (.ready pc)) :
    (((genK24NLaunch (plan128 v) env σ₀ C N).program a).segment pc).FootprintSound := by
  obtain ⟨pc0, hst⟩ := pcReach_started h
  obtain ⟨r, tx, hr, htx, rfl⟩ := genK24P_start_some hst
  rw [genK24P_program _ env σ₀ hr htx]
  exact stage_footprints (genK24P_stage v env hr hN htx hσ hcount h)

/-- **The `footprints` field on every run.** Every cursor an agent holds in a state of a run of
`genK24NLaunch` has a segment with sound footprints. -/
theorem genK24P_run_footprints (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {a : Agent} {pc : Except String Cursor} (hpc : f.pc a = some (.ready pc)) :
    (((genK24NLaunch (plan128 v) env σ₀ C N).program a).segment pc).FootprintSound :=
  genK24P_footprints_reach v env hN hσ hcount ((run_reach run).1 _ _ hpc)

/-- **The `footprints` field for an agent that never starts**, at every cursor (its program is
the blocked program). -/
theorem genK24P_footprints_idle (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {C N : Nat} {a : Agent} (h : genThreadsP C N a = none) (pc : Except String Cursor) :
    (((genK24NLaunch plan env σ₀ C N).program a).segment pc).FootprintSound := by
  simp only [genK24NLaunch, Nested.threadLaunch, h]
  exact ⟨(fun _ _ h => by cases h), (fun _ _ h => by cases h),
    (fun _ _ _ _ => ⟨rfl, rfl, fun _ h => by cases h⟩)⟩

/-! ## Round 12: the memory part of the fold -/

/-- A `barrier_signal` word is no channel control word of the hand model. -/
theorem word_not_ctrl (N d t : Nat) :
    ¬ IsChannelCtrlAddr N ⟨.global d, ⟨"barrier_signal"⟩, t⟩ := by
  rintro ⟨s, d', slot, h⟩
  fin_cases slot <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr] at h

/-- Under `K24CounterInit`, a thread whose hand image is at `.barrierWait` or later has fired its
`DD:208` release. -/
theorem img2_tokR (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N)) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (h2 : 2 ≤ chainPos (handImg N f r tx)) :
    tokR r tx ∈ f.history := by
  by_cases hn : f.pc (genAgent r tx) = none
  · exact (genK24P_hand_wait v env hN hσ hcount hinit run hr htx
      (genK24P_done_tokW v env hN hσ hcount run hr htx hn) r tx hr htx).1
  · by_contra hR
    simp only [handImg, handPC, hn, if_false, hR] at h2
    split at h2 <;> simp [chainPos] at h2

/-- **The fold with its memory part on the `barrier_signal` words** (under `K24CounterInit`).
For every state `f` of every run of the generated launch from `σ` there is a run of
`repairedK24Launch` from the same `σ` with each rank agent ready at its folded image, and for the
word `barrier_signal[t]` of rank `d` (written by thread `d` of rank `t`) holding `n` in `σ`: the
hand run leaves it at `n` (the hand model has no such word; its arrival is a counter bump), and
the generated word is `n` before the writer's `DD:208` word release and `n + 1` after it, in
particular once rank `t`'s folded image is at `.barrierWait` or later. -/
theorem genK24P_fold_words (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N))
    {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    ∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g ∧
      (∀ r : Fin N, g.pc (notifyAgent r) = some (.ready (posPC (rankPos N f r.val)))) ∧
      ∀ t d n, t < N → d < N → d < 128 →
        σ.cell ⟨.global d, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
        g.mem.cell ⟨.global d, ⟨"barrier_signal"⟩, t⟩ = .of .nat n ∧
        (Occurrence.issued (genAgent t d) (xRel N t d) ∉ f.history → f.mem.cell ⟨.global d, ⟨"barrier_signal"⟩, t⟩ = .of .nat n) ∧
        (Occurrence.issued (genAgent t d) (xRel N t d) ∈ f.history →
          f.mem.cell ⟨.global d, ⟨"barrier_signal"⟩, t⟩ = .of .nat (SignalOp.add.apply n 1)) ∧
        (2 ≤ rankPos N f t →
          f.mem.cell ⟨.global d, ⟨"barrier_signal"⟩, t⟩ = .of .nat (SignalOp.add.apply n 1)) := by
  obtain ⟨xs, g, hrun, hg⟩ := genK24P_fold v env hN hσ hcount hinit hsym run σ
  refine ⟨xs, g, hrun, hg, fun t d n ht hd hd' hn => ?_⟩
  have hI := k24Inv_of_run N vv Bool.false σ hrun
  have hW := genK24P_word_value v env hN hσ hcount run ht hd hd'
  refine ⟨hI.2.2.2.2.1 _ (word_not_ctrl N d t) ▸ hn, fun hm => (hW.1 hm).trans hn,
    fun hm => hW.2 hm n hn, fun h2 => hW.2 ?_ n hn⟩
  exact genK24P_rel_xrel v env hN hσ hcount run ht hd hd'
    (img2_tokR v env hN hσ hcount hinit run ht hd' (h2.trans (rankPos_le N f t hd')))

/-- **The fold with its memory part on the four channel control tensors, hand side** (under
`K24CounterInit`). In the hand run of the fold, a rank whose folded image is past `.zeroCtrl`
(all 128 of its generated threads are past their `DD:203`–`DD:206` clears) has every channel
control word `ctrlAddr s r slot`, `s < N`, at the hand zero `.of .nat 0`; these are the cells `[0, s]`
of the generated control tensors (`genK24P_ctrl_addr`), which the generated thread
`s / v % 128` of rank `r` clears to `zeroCell` (`genK24P_hand_store_owner`, `genK24P_clears_after`). -/
theorem genK24P_fold_ctrl (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N))
    {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    ∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g ∧
      (∀ r : Fin N, g.pc (notifyAgent r) = some (.ready (posPC (rankPos N f r.val)))) ∧
      (∀ p, ¬ IsChannelCtrlAddr N p → g.mem.cell p = σ.cell p) ∧
      ∀ r : Fin N, 1 ≤ rankPos N f r.val → ∀ (s : Fin N) (slot : Fin 4),
        g.mem.cell (ctrlAddr s.val r.val slot) = .of .nat 0 ∧
        (ctrlView C N r.val (slotRegion slot)).addrAt [0, s.val] = ctrlAddr s.val r.val slot := by
  obtain ⟨xs, g, hrun, hg⟩ := genK24P_fold v env hN hσ hcount hinit hsym run σ
  have hI := k24Inv_of_run N vv Bool.false σ hrun
  refine ⟨xs, g, hrun, hg, hI.2.2.2.2.1, fun r h1 s slot => ⟨?_, genK24P_ctrl_addr C N r.val s.val slot⟩⟩
  obtain ⟨opc, hc, -⟩ := hI.2.2.2.1 r
  have hz := (hI.2.2.2.2.2.1 r).2.1
  have hgr := hg r
  rw [hgr] at hc
  generalize hq : rankPos N f r.val = n at hc hgr h1
  cases opc with
  | none => cases hc
  | some pc =>
    obtain ⟨hv, hc⟩ := hc
    rcases hc with hc | ⟨h, k, -, hc⟩
    · have hpc : posPC n = pc := VeriTile.Dist.Cursor.ready.inj (Option.some.inj hc)
      subst hpc
      refine hz _ ⟨hv, .inl hgr⟩ ?_ s slot
      rcases n with _ | _ | _ | n
      · omega
      all_goals simp [posPC, k24Idx]
    · exact absurd hc (by simp)

/-- **The control-tensor store map with values.** For `0 < C` and `s < N`, the hand model's
`zeroCtrl s slot` store of rank `r` writes `.of .nat 0` to `ctrlAddr s r slot`; the generated
thread `s / v % 128` of rank `r`, at its `DD:203`–`DD:206` cursor, writes `zeroCell` to the same
cell. -/
theorem genK24P_ctrl_cleared (v C N r s : Nat) (hC : 0 < C) (hs : s < N) (slot : Fin 4)
    {p2 : Cursor} (ht : p2.todo = k24PTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hb : CtrlBound C N r p2.names) (σ : DistState) :
    ∃ f, p2.after (genArgsP C N r (s / v % 128)).worker σ (genLibP (plan128 v) C N r (s / v % 128)) =
        .ok f ∧ f.memory.cell (ctrlAddr s r slot) = zeroCell C N r "channel_start_offset" := by
  obtain ⟨f, hf, -, hc⟩ := genK24P_clears_after v C N r (s / v % 128) (Nat.mod_lt _ (by decide))
    ht hsig hpend hb σ
  refine ⟨f, hf, (hc _).1 ⟨slotRegion slot, ?_, genK24P_hand_store_owner hC hs slot⟩⟩
  fin_cases slot <;> simp [slotRegion, ctrlRegions]


/-! ## Round 13: the generated control cells as a run invariant, and the `C = 1` postcondition -/

/-- #2804 F21. The first group after the clears: the word release if `tx < N`, else the release
arrival. -/
def relHead (N r tx : Nat) : Emission := if tx < N then xRel N r tx else eRel r tx

theorem relHead_ne {N r tx : Nat} {x : Emission}
    (hx : x = eArr r tx ∨ x = eWait1 N r tx ∨ x = eWait2 N r tx ∨ x = eLd r tx ∨
      ∃ j, x = eSync r tx j) : x ≠ relHead N r tx := by
  unfold relHead; split
  · exact (other_ne hx).2
  · exact (other_ne hx).1

theorem stMid_lt {v C N r tx : Nat} {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : StMid v C N r tx c) : tx < N := by cases h <;> assumption

/-- #2804 F21. A thread that has not issued its first group after the clears is at a
pre-release stage. -/
theorem pre_of_not_head {v C N : Nat} {σ₀ σ : DistState} {s : Config (Except String Cursor)}
    {r tx : Nat} (hI : ThreadInv v C N σ₀ σ s r tx)
    (hm : Occurrence.issued (genAgent r tx) (relHead N r tx) ∉ s.history)
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (hc : s.pc (genAgent r tx) = some c) :
    StPre v C N r tx σ₀ c := by
  by_cases hlt : tx < N
  · have hx : Occurrence.issued (genAgent r tx) (xRel N r tx) ∉ s.history := by
      simpa [relHead, hlt] using hm
    have he : Occurrence.issued (genAgent r tx) (eRel r tx) ∉ s.history :=
      fun he => hx ((hI.2.2.1 he).2 hlt)
    exact (hI.1 he hx).1 c hc
  · have he : Occurrence.issued (genAgent r tx) (eRel r tx) ∉ s.history := by
      simpa [relHead, hlt] using hm
    by_cases hx : Occurrence.issued (genAgent r tx) (xRel N r tx) ∈ s.history
    · exact absurd (stMid_lt (hI.2.1 he hx c hc)) hlt
    · exact (hI.1 he hx).1 c hc

/-- UNSIGNED (round 13). Thread `tx` of rank `r` is past its clears (`DD:203`–`DD:206`): it has
issued its `DD:208` release arrival, it waits at that arrival, or it has finished. -/
def PastClears (N : Nat) (s : Config (Except String Cursor)) (r tx : Nat) : Prop :=
  Occurrence.issued (genAgent r tx) (relHead N r tx) ∈ s.history ∨
    (∃ t k, s.pc (genAgent r tx) = some (.waiting (relHead N r tx) t k)) ∨
    s.pc (genAgent r tx) = none

/-- UNSIGNED (round 13). The generated control-cell invariant: every cell of the share of a
thread past its clears holds `zeroCell`, and every cell that is no thread's own cell and not in
`barrier_signal` keeps its start value. -/
def CtrlInv (v C N : Nat) (σ : DistState) (s : Config (Except String Cursor)) : Prop :=
  (∀ r tx, r < N → tx < 128 → PastClears N s r tx → ∀ p, ClearedBy v C N r tx p →
    s.mem.cell p = zeroCell C N r "channel_start_offset") ∧
  ∀ p, (∀ r tx, r < N → tx < 128 → ¬ OwnCell v C N r tx p) → p.region ≠ ⟨"barrier_signal"⟩ →
    s.mem.cell p = σ.cell p

theorem locCell_not_cleared {v C N r tx r' tx' : Nat} {p : Addr} (hl : LocCell r tx p)
    (hc : ClearedBy v C N r' tx' p) : False := by
  obtain ⟨-, -, hs, -⟩ := clearedBy_addr hc
  rw [LocCell, hs] at hl; cases hl

theorem cleared_not_word {v C N r tx : Nat} {p : Addr} (h : ClearedBy v C N r tx p) :
    p.region ≠ ⟨"barrier_signal"⟩ := by
  obtain ⟨g, hg, -, hn, -⟩ := clearedBy_addr h
  rw [hn]; intro he; cases he; simp [ctrlRegions] at hg

/-- A ready stage's segment keeps a zero cell of the thread's share at zero (the write-set split
of `SegOwn`). -/
theorem ready_keeps_zero {v C N r tx : Nat} {σ₀ : DistState} {pc : Except String Cursor}
    (hs : StPre v C N r tx σ₀ (.ready pc) ∨ StMid v C N r tx (.ready pc) ∨
      StPost v C N r tx (.ready pc)) {m m' : DistState}
    (h : ((prog v C N r tx).segment pc).run m = some m') {p : Addr} (hp : ClearedBy v C N r tx p)
    (hz : m.cell p = zeroCell C N r "channel_start_offset") :
    m'.cell p = zeroCell C N r "channel_start_offset" := by
  have key : ∀ q, pc = .ok q → SegOwn v C N r tx q →
      m'.cell p = zeroCell C N r "channel_start_offset" := by
    intro q hq hS
    subst hq
    rcases hS.2.2 with hL | hZ
    · rw [genK24P_seg_frame v C N r tx _ h fun hw => locCell_not_cleared (hL m p hw) hp, hz]
    · exact hZ m m' h p hp
  rcases hs with hs | hs | hs <;> cases hs
  · exact key _ rfl (segOwn_start v C N r tx σ₀)
  all_goals first
    | (rename_i hS _; exact key _ rfl hS)
    | (simp [prog, progP, Nested.program] at h)

/-- A pre-release ready stage emits a group; when its head is the first group after the clears
(`relHead`), the stage is the clearing cursor. -/
theorem stPre_ready_next (v : Nat) {C N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hcount : 128 * N < 2 ^ 31) {σ₀ : DistState} {pc : Except String Cursor}
    (h : StPre v C N r tx σ₀ (.ready pc)) (σ : DistState) :
    ∃ h' t k, (prog v C N r tx).next pc σ = .emitGroup h' t k ∧
      (h' = relHead N r tx → ∃ q, pc = .ok q ∧ SegZero v C N r tx q) := by
  cases h with
  | start =>
    obtain ⟨k, hk, -⟩ := genK24P_K1 v hr htx hcount σ₀ σ
    exact ⟨_, _, _, hk, fun he => absurd he (relHead_ne (N := N) (x := eArr r tx) (.inl rfl))⟩
  | q1 _ hQ =>
    obtain ⟨k, hk, -⟩ := hQ σ
    exact ⟨_, _, _, hk, fun he => absurd he (relHead_ne (x := eWait1 N r tx) (.inr (.inl rfl)))⟩
  | q2 _ hQ =>
    by_cases hlt : tx < N
    · obtain ⟨k, hk, -⟩ := (q2_next hQ σ).1 hlt
      exact ⟨_, _, _, hk, fun _ => ⟨_, rfl, hQ.2⟩⟩
    · obtain ⟨k, hk, -⟩ := (q2_next hQ σ).2 (Nat.le_of_not_lt hlt)
      exact ⟨_, _, _, hk, fun _ => ⟨_, rfl, hQ.2⟩⟩

theorem ctrlInv_initial (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (σ : DistState) :
    CtrlInv v C N σ ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) := by
  refine ⟨fun r tx hr htx hP => ?_, fun p _ _ => rfl⟩
  have hst := genK24P_start (C := C) (plan128 v) env hr hN htx hσ
  rcases hP with hP | ⟨_, _, hP⟩ | hP
  · simp [Launch.initial] at hP
  · simp [Launch.initial, hst] at hP
  · simp [Launch.initial, hst] at hP

/-- **The control-cell invariant is kept by every step** (with `K24Inv`). -/
theorem ctrlInv_step (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hcount : 128 * N < 2 ^ 31) {σ : DistState} {s t : Config (Except String Cursor)} {c : Choice}
    (hK : K24Inv v C N σ₀ σ s) (hs : CtrlInv v C N σ s)
    (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) : CtrlInv v C N σ t := by
  obtain ⟨hpend, hthr, hinv⟩ := hK
  obtain ⟨hZ, hF⟩ := hs
  cases st with
  | segment atPC code owner access success =>
    rename_i b pc seg mem
    subst code
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hthr _ _ atPC
    have hprog := genK24P_program (C := C) (plan128 v) env σ₀ hrb htb
    have hIb := hinv rb tb hrb htb
    have hstb := thread_stage hIb atPC
    rw [hprog] at success
    have hfr : ∀ p, ¬ OwnCell v C N rb tb p → mem.cell p = s.mem.cell p := fun p hp =>
      genK24P_seg_frame v C N rb tb pc success fun hw => hp (ready_writes hstb _ hw)
    refine ⟨fun r tx hr htx hP p hp => ?_, fun p hp hreg => ?_⟩
    · show mem.cell p = _
      by_cases hab : genAgent r tx = genAgent rb tb
      · obtain ⟨h1, h2⟩ := genAgent_inj hab
        subst h1 h2
        by_cases hm : Occurrence.issued (genAgent r tx) (relHead N r tx) ∈ s.history
        · exact ready_keeps_zero hstb success hp (hZ r tx hr htx (.inl hm) p hp)
        · have hpre := pre_of_not_head hIb hm atPC
          obtain ⟨h', t', k, hk, hrel⟩ := stPre_ready_next v hr htx hcount hpre s.mem
          rcases hP with hP | ⟨t2, k2, hP⟩ | hP
          · have hP : _ ∈ s.history ++ _ := hP
            rcases List.mem_append.1 hP with hP | hP
            · exact absurd hP hm
            · simp at hP
          · have hP : ((prog v C N r tx).next pc s.mem).cursor =
                some (.waiting (relHead N r tx) t2 k2) := by
              have := hP; simp only [Function.update_self, hprog] at this; exact this
            rw [hk] at hP
            have he := cursor_emit hP
            simp only [VeriTile.Dist.Cursor.waiting.injEq] at he
            obtain ⟨q, rfl, hz⟩ := hrel he.1.symm
            exact hz _ _ success p hp
          · have hP : ((prog v C N r tx).next pc s.mem).cursor = none := by
              have := hP; simp only [Function.update_self, hprog] at this; exact this
            rw [hk] at hP
            simp [Next.cursor] at hP
      · have hP' : PastClears N s r tx := by
          rcases hP with hP | hP | hP
          · have hP : _ ∈ s.history ++ _ := hP
            rcases List.mem_append.1 hP with hP | hP
            · exact .inl hP
            · simp at hP
          · exact .inr (.inl (by simpa only [Function.update_of_ne hab] using hP))
          · exact .inr (.inr (by simpa only [Function.update_of_ne hab] using hP))
        rw [hfr p fun ho => hab (by
          obtain ⟨h1, h2⟩ := ownCell_unique (.inl hp) ho; rw [h1, h2])]
        exact hZ r tx hr htx hP' p hp
    · show mem.cell p = _
      rw [hfr p fun ho => hp rb tb hrb htb ho]
      exact hF p hp hreg
  | fire atPC owned events =>
    rename_i b h t' k final values
    obtain ⟨rb, tb, hrb, htb, rfl⟩ := hthr _ _ atPC
    have hIb := hinv rb tb hrb htb
    obtain ⟨-, hwr⟩ := group_facts (thread_stage hIb atPC)
    have hhist := fireGroup_history events
    have hfr : ∀ p, p.region ≠ ⟨"barrier_signal"⟩ → final.mem.cell p = s.mem.cell p := fun p hp =>
      fireGroup_cell events fun x hx k p' m hm hw he =>
        hp (by rw [← he, (hwr x hx k p' m hm hw).2]; rfl)
    refine ⟨fun r tx hr htx hP p hp => ?_, fun p hp hreg => ?_⟩
    · show final.mem.cell p = _
      rw [hfr p (cleared_not_word hp)]
      refine hZ r tx hr htx ?_ p hp
      by_cases hab : genAgent r tx = genAgent rb tb
      · obtain ⟨h1, h2⟩ := genAgent_inj hab
        subst h1 h2
        rcases hP with hP | ⟨_, _, hP⟩ | hP
        · have hP : _ ∈ final.history := hP
          rw [hhist, List.mem_append] at hP
          rcases hP with hP | hP
          · exact .inl hP
          · obtain ⟨x, hx, he⟩ := List.mem_map.1 hP
            simp only [Occurrence.issued.injEq, true_and] at he
            subst he
            by_cases hm : Occurrence.issued (genAgent r tx) (relHead N r tx) ∈ s.history
            · exact .inl hm
            · rcases stPre_fire (pre_of_not_head hIb hm atPC) values with
                ⟨rfl, hh, -⟩ | ⟨rfl, rfl, hlt, -⟩ | ⟨rfl, rfl, hle, -⟩
              · exact absurd (List.mem_singleton.1 hx).symm
                  (relHead_ne (N := N) (hh.elim .inl fun e => .inr (.inl e)))
              · have e : relHead N r tx = xRel N r tx := by simp [relHead, hlt]
                exact .inr (.inl ⟨_, _, by rw [e]; exact atPC⟩)
              · have e : relHead N r tx = eRel r tx := by simp [relHead, Nat.not_lt.2 hle]
                exact .inr (.inl ⟨_, _, by rw [e]; exact atPC⟩)
        · simp at hP
        · simp at hP
      · rcases hP with hP | hP | hP
        · have hP : _ ∈ final.history := hP
          rw [hhist, List.mem_append] at hP
          rcases hP with hP | hP
          · exact .inl hP
          · obtain ⟨x, -, he⟩ := List.mem_map.1 hP
            simp only [Occurrence.issued.injEq] at he
            exact absurd he.1.symm hab
        · exact .inr (.inl (by simpa only [Function.update_of_ne hab] using hP))
        · exact .inr (.inr (by simpa only [Function.update_of_ne hab] using hP))
    · show final.mem.cell p = _
      rw [hfr p hreg]
      exact hF p hp hreg
  | deliver outstanding => rw [hpend] at outstanding; simp at outstanding

/-- UNSIGNED (round 13). **The generated control-cell run invariant.** In every state of every
run of the generated launch from `σ`: once a thread has passed its clears (`DD:203`–`DD:206`),
every cell of its share of the four control tensors holds `zeroCell` and keeps it; every cell that
is no thread's own cell and not in `barrier_signal` keeps its value in `σ`. -/
theorem genK24P_run_ctrl (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    CtrlInv v C N σ f := by
  suffices ∀ s, K24Inv v C N σ₀ σ s → CtrlInv v C N σ s → ∀ {sched f},
      Run (genK24NLaunch (plan128 v) env σ₀ C N) s sched f → CtrlInv v C N σ f from
    this _ (k24Inv_initial v env hN hσ σ) (ctrlInv_initial v env hN hσ σ) run
  intro s hK hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (k24Inv_step v env hcount hK st) (ctrlInv_step v env hcount hK hs st)

/-- At `C = 1` every cell of a share of rank `r < N` is a hand channel control word. -/
theorem cleared_ctrl_c1 {v N r tx : Nat} (hr : r < N) {p : Addr} (h : ClearedBy v 1 N r tx p) :
    IsChannelCtrlAddr N p := by
  obtain ⟨region, hreg, hp⟩ := h
  obtain ⟨c, hc, s, hs, -, he⟩ := (genK24P_mem_clearShare region).1 hp
  obtain rfl : c = 0 := by omega
  simp only [ctrlRegions, List.mem_cons, List.not_mem_nil, or_false] at hreg
  rcases hreg with rfl | rfl | rfl | rfl
  · exact ⟨⟨s, hs⟩, ⟨r, hr⟩, 0, he.symm.trans (genK24P_ctrl_addr 1 N r s 0)⟩
  · exact ⟨⟨s, hs⟩, ⟨r, hr⟩, 1, he.symm.trans (genK24P_ctrl_addr 1 N r s 1)⟩
  · exact ⟨⟨s, hs⟩, ⟨r, hr⟩, 2, he.symm.trans (genK24P_ctrl_addr 1 N r s 2)⟩
  · exact ⟨⟨s, hs⟩, ⟨r, hr⟩, 3, he.symm.trans (genK24P_ctrl_addr 1 N r s 3)⟩

/-- UNSIGNED (round 13). **The postcondition of the generated launch at `C = 1`.** Every complete
run of the generated launch from `σ` ends with every hand channel control word `ctrlAddr s d slot`
at the generated zero `zeroCell`, every cell outside the hand control words, `barrier_signal` and
the thread-local cells at its value in `σ`, and so the three frame clauses of
`AfterNotifyCachedDispatchFrame` (`rank_prefix_matrix`, `recv_topk_idx`, `recv_topk_weights`). -/
theorem genK24P_post_c1 (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ 1 N)
      ((genK24NLaunch (plan128 v) env σ₀ 1 N).initial σ) sched f) (hc : Complete f) :
    (∀ s d : Fin N, ∀ slot : Fin 4,
      f.mem.cell (ctrlAddr s.val d.val slot) = zeroCell 1 N d.val "channel_start_offset") ∧
    (∀ p, ¬ IsChannelCtrlAddr N p → p.region ≠ ⟨"barrier_signal"⟩ →
      (∀ r tx, p.space ≠ .local ⟨r, [0]⟩ tx) → f.mem.cell p = σ.cell p) ∧
    (∀ s d : Fin N, f.mem.cell (rankPrefixAddr s.val d.val) = σ.cell (rankPrefixAddr s.val d.val)) ∧
    (∀ d : Fin N, ∀ row j : Nat,
      f.mem.cell (recvTopkIdxAddr d.val row j) = σ.cell (recvTopkIdxAddr d.val row j)) ∧
    (∀ d : Fin N, ∀ row j : Nat,
      f.mem.cell (recvTopkWeightAddr d.val row j) = σ.cell (recvTopkWeightAddr d.val row j)) := by
  have hI := genK24P_run_ctrl v env hN hσ hcount run
  have frame : ∀ p, ¬ IsChannelCtrlAddr N p → p.region ≠ ⟨"barrier_signal"⟩ →
      (∀ r tx, p.space ≠ .local ⟨r, [0]⟩ tx) → f.mem.cell p = σ.cell p := by
    intro p hp hw hl
    refine hI.2 p (fun r tx hr _ ho => ?_) hw
    rcases ho with ho | ho
    · exact hp (cleared_ctrl_c1 hr ho)
    · exact hl r tx ho
  refine ⟨fun s d slot => ?_, frame, fun s d => ?_, fun d row j => ?_, fun d row j => ?_⟩
  · exact hI.1 d.val _ d.isLt (Nat.mod_lt _ (by decide)) (.inr (.inr (hc.1 _))) _
      ⟨slotRegion slot, by fin_cases slot <;> simp [slotRegion, ctrlRegions],
        genK24P_hand_store_owner (by decide) s.isLt slot⟩
  · exact frame _ (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_rankPrefixAddr _ _ _ _ slot heq.symm)
      (by simp [rankPrefixAddr]) (by simp [rankPrefixAddr])
  · exact frame _ (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_recvTopkIdxAddr _ _ _ _ _ slot heq.symm)
      (by simp [recvTopkIdxAddr]) (by simp [recvTopkIdxAddr])
  · exact frame _ (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_recvTopkWeightAddr _ _ _ _ _ slot heq.symm)
      (by simp [recvTopkWeightAddr]) (by simp [recvTopkWeightAddr])

/-- UNSIGNED (round 13). **The postcondition transfer at `C = 1`.** For every complete run `f` of
the generated launch and every complete run `g` of `repairedK24Launch` from the same `σ`: `g`
meets the unsigned hand postcondition `AfterNotifyCachedDispatchFrame` (`repairedK24_implementsAll_frame`),
the two final memories agree on every cell outside the hand control words, `barrier_signal` and
the thread-local cells, and on each hand control word the hand zero `.of .nat 0` is the generated
`zeroCell`. -/
theorem genK24P_post_transfer_c1 (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    (hnum : σ.numRanks = N) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ 1 N)
      ((genK24NLaunch (plan128 v) env σ₀ 1 N).initial σ) sched f) (hc : Complete f)
    {xs : Schedule} {g : Config K24PC}
    (hrun : Run (repairedK24Launch N repairedNotifyVariant)
      ((repairedK24Launch N repairedNotifyVariant).initial σ) xs g) (hg : Complete g) :
    AfterNotifyCachedDispatchFrame N σ g.mem ∧
    (∀ p, ¬ IsChannelCtrlAddr N p → p.region ≠ ⟨"barrier_signal"⟩ →
      (∀ r tx, p.space ≠ .local ⟨r, [0]⟩ tx) → f.mem.cell p = g.mem.cell p) ∧
    ∀ s d : Fin N, ∀ slot : Fin 4, g.mem.cell (ctrlAddr s.val d.val slot) = .of .nat 0 ∧
      f.mem.cell (ctrlAddr s.val d.val slot) = zeroCell 1 N d.val "channel_start_offset" := by
  have hpost := (repairedK24_implementsAll_frame N σ hnum).2 xs g hrun hg
  have hgen := genK24P_post_c1 v env hN hσ hcount run hc
  refine ⟨hpost, fun p hp hw hl => (hgen.2.1 p hp hw hl).trans
    (repairedK24_frame N σ hrun hp).symm, fun s d slot => ⟨?_, hgen.1 s d slot⟩⟩
  obtain ⟨h0, h1, h2, h3⟩ := hpost.2.1 s d
  fin_cases slot
  exacts [h0, h1, h2, h3]

/-- UNSIGNED (round 13). **Toward the converse of the fold: the clearing step is enabled.** In every
reachable state of the generated launch, a thread ready at its clearing cursor (`Q2`) can take its
segment step, which needs no premise on groups (F21); after it the thread is past its clears and
its whole share holds `zeroCell`. This is one thread's part of the hand `.zeroCtrl` edges of its
rank; the block of 128 such steps and the release group are not stated here. -/
theorem genK24P_clear_step (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) {q : Cursor}
    (hpc : f.pc (genAgent r tx) = some (.ready (.ok q))) (hQ : Q2 v C N r tx q) :
    ∃ u, step (genK24NLaunch (plan128 v) env σ₀ C N) f (.agent (genAgent r tx)) u ∧
      PastClears N u r tx ∧
      ∀ p, ClearedBy v C N r tx p → u.mem.cell p = zeroCell C N r "channel_start_offset" := by
  obtain ⟨u, st⟩ := genK24P_seg_step v env hN hσ hcount run hr htx hpc
  have hI := genK24P_run_ctrl v env hN hσ hcount (run_snoc run st)
  have hprog := genK24P_program (C := C) (plan128 v) env σ₀ hr htx
  have hP : PastClears N u r tx := by
    cases st with
    | segment atPC code owner access success =>
      rw [hpc] at atPC
      cases atPC
      by_cases hlt : tx < N
      · obtain ⟨k, hk, -⟩ := (q2_next hQ f.mem).1 hlt
        have e : relHead N r tx = xRel N r tx := by simp [relHead, hlt]
        refine .inr (.inl ⟨[], k, ?_⟩)
        simp only [Function.update_self, hprog, e]
        rw [hk]; rfl
      · obtain ⟨k, hk, -⟩ := (q2_next hQ f.mem).2 (Nat.le_of_not_lt hlt)
        have e : relHead N r tx = eRel r tx := by simp [relHead, hlt]
        refine .inr (.inl ⟨[], k, ?_⟩)
        simp only [Function.update_self, hprog, e]
        rw [hk]; rfl
    | fire atPC => rw [hpc] at atPC; cases atPC
  exact ⟨u, st, hP, fun p hp => hI.1 r tx hr htx hP p hp⟩

#axiomsClean clear_contract_lookup
#axiomsClean threadFillOk_ctrl
#axiomsClean clear_run
#axiomsClean genK24P_clears_after
#axiomsClean ctrlBound_of
#axiomsClean genK24P_thread_run_fill
#axiomsClean genK24P_start_some
#axiomsClean fireGroup_history
#axiomsClean runReach_initial
#axiomsClean runReach_step
#axiomsClean run_reach
#axiomsClean fireGroup_load
#axiomsClean progP_error
#axiomsClean pcReach_started
#axiomsClean genK24P_stage
#axiomsClean genK24P_run_events
#axiomsClean genK24P_run_reads_no_extra
#axiomsClean genK24P_frame_events
#axiomsClean genEvent_half
#axiomsClean genK24P_error_stuck
#axiomsClean genK24P_group_events
#axiomsClean loadValue_word
#axiomsClean loadValue_word_big
#axiomsClean genK24P_ld_word_ok
#axiomsClean genK24P_ld_word_big
#axiomsClean genK24P_word_no_wrap
#axiomsClean genEvent_not_initiate
#axiomsClean fireGroup_pending
#axiomsClean genK24P_run_no_delivery
#axiomsClean genK24P_event_atomic
#axiomsClean genK24P_events_atomicFor
#axiomsClean genK24P_word_hb
#axiomsClean word_count_int
#axiomsClean genK24P_word_release_blocked
#axiomsClean segOwn_nil
#axiomsClean segOwn_start
#axiomsClean segOwn_clears
#axiomsClean segOwn_tail
#axiomsClean segOwn_wb
#axiomsClean footIn_seq
#axiomsClean footIn_cond
#axiomsClean wb_foot
#axiomsClean clear_foot
#axiomsClean genK24P_K1
#axiomsClean genK24P_run_segments
#axiomsClean clearedBy_addr
#axiomsClean ownCell_unique
#axiomsClean ownCell_not_word
#axiomsClean genK24P_event_cells
#axiomsClean segment_access
#axiomsClean genK24P_occ
#axiomsClean genK24P_drf
#axiomsClean genK24P_frame
#axiomsClean genK24P_word_writer
#axiomsClean genK24P_released_word_ok
#axiomsClean atMostOnce_append
#axiomsClean atMostOnce_new
#axiomsClean fire_cell
#axiomsClean fireGroup_cell
#axiomsClean genK24P_seg_frame
#axiomsClean tRel_eq
#axiomsClean stPre_next
#axiomsClean stPost_next
#axiomsClean stPre_fire
#axiomsClean stMid_next
#axiomsClean stMid_fire
#axiomsClean stPost_fire
#axiomsClean member_no_write
#axiomsClean xRel_writes
#axiomsClean genAgent_inj
#axiomsClean wordOf_inj
#axiomsClean group_facts
#axiomsClean ready_writes
#axiomsClean thread_stage
#axiomsClean k24Inv_initial
#axiomsClean xrel_group_cell
#axiomsClean eRel_ne_xRel
#axiomsClean other_ne
#axiomsClean threadInv_frame
#axiomsClean singleton_once
#axiomsClean k24Inv_step
#axiomsClean genK24P_run_inv
#axiomsClean genK24P_word_once
#axiomsClean genK24P_word_value
#axiomsClean genK24P_rel_xrel
#axiomsClean stage_ld
#axiomsClean genK24P_load_cell
#axiomsClean value_c0
#axiomsClean nodup_filter_of_once
#axiomsClean count_bound
#axiomsClean q2_next
#axiomsClean k2'_of_arr
#axiomsClean stA_next
#axiomsClean stB_next
#axiomsClean stM_next
#axiomsClean stA_fire
#axiomsClean stB_fire
#axiomsClean stM_fire
#axiomsClean early_not_ld
#axiomsClean group_members
#axiomsClean isC0_members
#axiomsClean pInv_frame
#axiomsClean cInv_initial
#axiomsClean post_ne_arr
#axiomsClean wait2_all_released
#axiomsClean cInv_step
#axiomsClean genK24P_run_cinv
#axiomsClean genK24P_writer_released
#axiomsClean genK24P_load_ok
#axiomsClean eRel_hand_event
#axiomsClean hand_barrierArrive
#axiomsClean genK24P_handPC
#axiomsClean genK24P_hand_wait
#axiomsClean genK24P_load_any
#axiomsClean genK24P_groups_within
#axiomsClean genK24P_groups_reach
#axiomsClean within_self
#axiomsClean genK24P_program_owner
#axiomsClean genK24P_nestedPath
#axiomsClean genK24P_uniqueThreadPath
#axiomsClean genK24P_pidLength
#axiomsClean genK24P_frame_three
#axiomsClean seg_some_of_emit
#axiomsClean stage_ready_runs
#axiomsClean fin_seg_run
#axiomsClean stage_ready_run
#axiomsClean stage_segOwn
#axiomsClean ownCell_accessible
#axiomsClean not_inFlight_noInit
#axiomsClean genK24P_noInit
#axiomsClean not_pendingFence_nil
#axiomsClean genK24P_seg_step
#axiomsClean single_bump_fires
#axiomsClean single_wait
#axiomsClean single_load
#axiomsClean rel_fires
#axiomsClean xrel_fires
#axiomsClean run_snoc
#axiomsClean run_prefix_ind
#axiomsClean genK24P_no_err
#axiomsClean genK24P_wait_fires_or_blocked
#axiomsClean genK24P_not_fault
#axiomsClean stageE_stage
#axiomsClean sd_ge
#axiomsClean stageE_le
#axiomsClean cursor_emit'
#axiomsClean stageE_next
#axiomsClean stageE_fire
#axiomsClean stageE_ready_ne
#axiomsClean stageE_waiting_at
#axiomsClean cnt_snoc
#axiomsClean eInv_initial
#axiomsClean eInv_step
#axiomsClean genK24P_run_einv
#axiomsClean value_cnt
#axiomsClean genK24P_bump_add
#axiomsClean filter_len_ge
#axiomsClean blocked_singleton
#axiomsClean genK24P_word_nat
#axiomsClean genK24P_live
#axiomsClean run_append
#axiomsClean genK24P_completes
#axiomsClean zero_path
#axiomsClean chain_path
#axiomsClean handImg_cases
#axiomsClean step_history
#axiomsClean handImg_mono
#axiomsClean genK24P_step_image
#axiomsClean genK24P_run_image
#axiomsClean posPC_chain
#axiomsClean chainPos_posPC
#axiomsClean chainPos_le
#axiomsClean edge_mono
#axiomsClean path_mono
#axiomsClean hand_initial_pc
#axiomsClean hand_arrived
#axiomsClean hand_edge_run
#axiomsClean hand_path_run
#axiomsClean hand_move
#axiomsClean hand_targets
#axiomsClean stageE_ready7
#axiomsClean stageE_wait7
#axiomsClean winv_step
#axiomsClean genK24P_run_winv
#axiomsClean genK24P_done_tokW
#axiomsClean rankPos_le
#axiomsClean le_rankPos
#axiomsClean img3_none
#axiomsClean img_ge2
#axiomsClean genK24P_fold
#axiomsClean genK24P_rank_step_image
#axiomsClean genK24P_completes_fold
#axiomsClean sameLocal_symm'
#axiomsClean nested_nextLocal
#axiomsClean genThreadsP_some
#axiomsClean genK24P_localNext
#axiomsClean ownL_succ
#axiomsClean grp_actor
#axiomsClean grp_ready
#axiomsClean grp_wait
#axiomsClean oinv_step
#axiomsClean genK24P_run_oinv
#axiomsClean grp_late
#axiomsClean ownL16_eq
#axiomsClean ownL_prefix
#axiomsClean own_disc
#axiomsClean genK24P_rosters
#axiomsClean segFS_scoped
#axiomsClean segFS_nil
#axiomsClean segOwn_fin
#axiomsClean stage_footprints
#axiomsClean genK24P_footprints_reach
#axiomsClean genK24P_run_footprints
#axiomsClean genK24P_footprints_idle
#axiomsClean word_not_ctrl
#axiomsClean img2_tokR
#axiomsClean genK24P_fold_words
#axiomsClean genK24P_fold_ctrl
#axiomsClean genK24P_ctrl_cleared

#axiomsClean footIn_mono
#axiomsClean wb_loc
#axiomsClean segIn_flat
#axiomsClean segLoc_flat
#axiomsClean effect_loc
#axiomsClean seg_run_after
#axiomsClean segZero_clears
#axiomsClean locCell_not_cleared
#axiomsClean cleared_not_word
#axiomsClean ready_keeps_zero
#axiomsClean stPre_ready_next
#axiomsClean relHead_ne
#axiomsClean stMid_lt
#axiomsClean pre_of_not_head
#axiomsClean ctrlInv_initial
#axiomsClean ctrlInv_step
#axiomsClean genK24P_run_ctrl
#axiomsClean cleared_ctrl_c1
#axiomsClean genK24P_post_c1
#axiomsClean genK24P_post_transfer_c1
#axiomsClean genK24P_clear_step

#print axioms clear_contract_lookup
#print axioms threadFillOk_ctrl
#print axioms clear_run
#print axioms genK24P_clears_after
#print axioms ctrlBound_of
#print axioms genK24P_thread_run_fill
#print axioms genK24P_start_some
#print axioms fireGroup_history
#print axioms runReach_initial
#print axioms runReach_step
#print axioms run_reach
#print axioms fireGroup_load
#print axioms progP_error
#print axioms pcReach_started
#print axioms genK24P_stage
#print axioms genK24P_run_events
#print axioms genK24P_run_reads_no_extra
#print axioms genK24P_frame_events
#print axioms genEvent_half
#print axioms genK24P_error_stuck
#print axioms genK24P_group_events
#print axioms loadValue_word
#print axioms loadValue_word_big
#print axioms genK24P_ld_word_ok
#print axioms genK24P_ld_word_big
#print axioms genK24P_word_no_wrap
#print axioms genEvent_not_initiate
#print axioms fireGroup_pending
#print axioms genK24P_run_no_delivery
#print axioms genK24P_event_atomic
#print axioms genK24P_events_atomicFor
#print axioms genK24P_word_hb
#print axioms word_count_int
#print axioms genK24P_word_release_blocked
#print axioms segOwn_nil
#print axioms segOwn_start
#print axioms segOwn_clears
#print axioms segOwn_tail
#print axioms segOwn_wb
#print axioms footIn_seq
#print axioms footIn_cond
#print axioms wb_foot
#print axioms clear_foot
#print axioms genK24P_K1
#print axioms genK24P_run_segments
#print axioms clearedBy_addr
#print axioms ownCell_unique
#print axioms ownCell_not_word
#print axioms genK24P_event_cells
#print axioms segment_access
#print axioms genK24P_occ
#print axioms genK24P_drf
#print axioms genK24P_frame
#print axioms genK24P_word_writer
#print axioms genK24P_released_word_ok
#print axioms atMostOnce_append
#print axioms atMostOnce_new
#print axioms fire_cell
#print axioms fireGroup_cell
#print axioms genK24P_seg_frame
#print axioms tRel_eq
#print axioms stPre_next
#print axioms stPost_next
#print axioms stPre_fire
#print axioms stMid_next
#print axioms stMid_fire
#print axioms stPost_fire
#print axioms member_no_write
#print axioms xRel_writes
#print axioms genAgent_inj
#print axioms wordOf_inj
#print axioms group_facts
#print axioms ready_writes
#print axioms thread_stage
#print axioms k24Inv_initial
#print axioms xrel_group_cell
#print axioms eRel_ne_xRel
#print axioms other_ne
#print axioms threadInv_frame
#print axioms singleton_once
#print axioms k24Inv_step
#print axioms genK24P_run_inv
#print axioms genK24P_word_once
#print axioms genK24P_word_value
#print axioms genK24P_rel_xrel
#print axioms stage_ld
#print axioms genK24P_load_cell
#print axioms value_c0
#print axioms nodup_filter_of_once
#print axioms count_bound
#print axioms q2_next
#print axioms k2'_of_arr
#print axioms stA_next
#print axioms stB_next
#print axioms stM_next
#print axioms stA_fire
#print axioms stB_fire
#print axioms stM_fire
#print axioms early_not_ld
#print axioms group_members
#print axioms isC0_members
#print axioms pInv_frame
#print axioms cInv_initial
#print axioms post_ne_arr
#print axioms wait2_all_released
#print axioms cInv_step
#print axioms genK24P_run_cinv
#print axioms genK24P_writer_released
#print axioms genK24P_load_ok
#print axioms eRel_hand_event
#print axioms hand_barrierArrive
#print axioms genK24P_handPC
#print axioms genK24P_hand_wait
#print axioms genK24P_load_any
#print axioms genK24P_groups_within
#print axioms genK24P_groups_reach
#print axioms within_self
#print axioms genK24P_program_owner
#print axioms genK24P_nestedPath
#print axioms genK24P_uniqueThreadPath
#print axioms genK24P_pidLength
#print axioms genK24P_frame_three
#print axioms seg_some_of_emit
#print axioms stage_ready_runs
#print axioms fin_seg_run
#print axioms stage_ready_run
#print axioms stage_segOwn
#print axioms ownCell_accessible
#print axioms not_inFlight_noInit
#print axioms genK24P_noInit
#print axioms not_pendingFence_nil
#print axioms genK24P_seg_step
#print axioms single_bump_fires
#print axioms single_wait
#print axioms single_load
#print axioms rel_fires
#print axioms xrel_fires
#print axioms run_snoc
#print axioms run_prefix_ind
#print axioms genK24P_no_err
#print axioms genK24P_wait_fires_or_blocked
#print axioms genK24P_not_fault
#print axioms stageE_stage
#print axioms sd_ge
#print axioms stageE_le
#print axioms cursor_emit'
#print axioms stageE_next
#print axioms stageE_fire
#print axioms stageE_ready_ne
#print axioms stageE_waiting_at
#print axioms cnt_snoc
#print axioms eInv_initial
#print axioms eInv_step
#print axioms genK24P_run_einv
#print axioms value_cnt
#print axioms genK24P_bump_add
#print axioms filter_len_ge
#print axioms blocked_singleton
#print axioms genK24P_word_nat
#print axioms genK24P_live
#print axioms run_append
#print axioms genK24P_completes
#print axioms zero_path
#print axioms chain_path
#print axioms handImg_cases
#print axioms step_history
#print axioms handImg_mono
#print axioms genK24P_step_image
#print axioms genK24P_run_image
#print axioms posPC_chain
#print axioms chainPos_posPC
#print axioms chainPos_le
#print axioms edge_mono
#print axioms path_mono
#print axioms hand_initial_pc
#print axioms hand_arrived
#print axioms hand_edge_run
#print axioms hand_path_run
#print axioms hand_move
#print axioms hand_targets
#print axioms stageE_ready7
#print axioms stageE_wait7
#print axioms winv_step
#print axioms genK24P_run_winv
#print axioms genK24P_done_tokW
#print axioms rankPos_le
#print axioms le_rankPos
#print axioms img3_none
#print axioms img_ge2
#print axioms genK24P_fold
#print axioms genK24P_rank_step_image
#print axioms genK24P_completes_fold
#print axioms sameLocal_symm'
#print axioms nested_nextLocal
#print axioms genThreadsP_some
#print axioms genK24P_localNext
#print axioms ownL_succ
#print axioms grp_actor
#print axioms grp_ready
#print axioms grp_wait
#print axioms oinv_step
#print axioms genK24P_run_oinv
#print axioms grp_late
#print axioms ownL16_eq
#print axioms ownL_prefix
#print axioms own_disc
#print axioms genK24P_rosters
#print axioms segFS_scoped
#print axioms segFS_nil
#print axioms segOwn_fin
#print axioms stage_footprints
#print axioms genK24P_footprints_reach
#print axioms genK24P_run_footprints
#print axioms genK24P_footprints_idle
#print axioms word_not_ctrl
#print axioms img2_tokR
#print axioms genK24P_fold_words
#print axioms genK24P_fold_ctrl
#print axioms genK24P_ctrl_cleared

#print axioms footIn_mono
#print axioms wb_loc
#print axioms segIn_flat
#print axioms segLoc_flat
#print axioms effect_loc
#print axioms seg_run_after
#print axioms segZero_clears
#print axioms locCell_not_cleared
#print axioms cleared_not_word
#print axioms ready_keeps_zero
#print axioms stPre_ready_next
#print axioms relHead_ne
#print axioms stMid_lt
#print axioms pre_of_not_head
#print axioms ctrlInv_initial
#print axioms ctrlInv_step
#print axioms genK24P_run_ctrl
#print axioms cleared_ctrl_c1
#print axioms genK24P_post_c1
#print axioms genK24P_post_transfer_c1
#print axioms genK24P_clear_step

/-! ## Round 14: the value map and `numRanks` of the final state -/

/-- UNSIGNED (round 14). **The value map from generated cells to hand cells.** A non-negative
`int` cell `n` is the hand cell `.of .nat n`; every other cell is itself. -/
def natOfIntCell : VeriTile.Triton.MemCell → VeriTile.Triton.MemCell
  | ⟨.int, z⟩ => if 0 ≤ (z : Int) then .of .nat (z : Int).toNat else ⟨.int, z⟩
  | c => c

/-- UNSIGNED (round 14). The map sends the generated int32 zero to the hand zero. -/
theorem natOfIntCell_zeroCell (C N r : Nat) (region : String) :
    natOfIntCell (zeroCell C N r region) = .of .nat 0 := rfl

/-- UNSIGNED (round 14). The map sends every non-negative `int` cell to the `nat` cell of the
same number. -/
theorem natOfIntCell_ofNat (n : Nat) :
    natOfIntCell (.of .int (n : Int)) = .of .nat n := by
  simp [natOfIntCell, VeriTile.Triton.MemCell.of]

/-- UNSIGNED (round 14). The two zeros are different cells, so the map is needed:
`zeroCell` reads as no `nat`. -/
theorem zeroCell_ne_nat0 (C N r : Nat) (region : String) :
    zeroCell C N r region ≠ .of .nat 0 ∧ (zeroCell C N r region).readAs .nat = none := by
  refine ⟨fun h => ?_, rfl⟩
  have := congrArg Sigma.fst h
  simp [zeroCell, ctrlView, VeriTile.Triton.MemCell.of] at this

open Classical in
/-- UNSIGNED (round 14). The generated memory read through the value map on the hand control
words, and as it is everywhere else. -/
noncomputable def ctrlNat (N : Nat) (m : DistState) : DistState :=
  { m with cell := fun p => if IsChannelCtrlAddr N p then natOfIntCell (m.cell p) else m.cell p }

theorem ctrlNat_off {N : Nat} {m : DistState} {p : Addr} (hp : ¬ IsChannelCtrlAddr N p) :
    (ctrlNat N m).cell p = m.cell p := by
  simp [ctrlNat, hp]

theorem ctrlNat_on {N : Nat} {m : DistState} {p : Addr} (hp : IsChannelCtrlAddr N p) :
    (ctrlNat N m).cell p = natOfIntCell (m.cell p) := by
  simp [ctrlNat, hp]

/-- UNSIGNED (round 14). **Named premise.** The cell writes of the environment keep `numRanks`.
The generated launch takes its `cells` from `env`, and `CellWrites` says nothing about
`numRanks`. -/
def NumRanksCells (w : CellWrites) : Prop := ∀ s p v, (w.put s p v).numRanks = s.numRanks

/-- UNSIGNED (round 14). The hand cell writes meet `NumRanksCells`. -/
theorem numRanksCells_notify : NumRanksCells notifyCellWrites := fun _ _ _ => rfl

open private bumpMem from VeriTile.Dist.Exec in
/-- UNSIGNED (round 14). An event keeps `numRanks` under `NumRanksCells`. -/
theorem fire_numRanks {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pend : List Outstanding} {v : Option VeriTile.Triton.MemCell} (hw : NumRanksCells l.cells)
    (f : Fire l s x mem pend v) : mem.numRanks = s.mem.numRanks := by
  cases f with
  | store => exact hw _ _ _
  | update => exact hw _ _ _
  | bump a b old read =>
    unfold bumpMem
    split
    · exact hw _ _ _
    · rfl
  | discardAdd => exact hw _ _ _
  | load => rfl
  | fence => rfl
  | wait => rfl
  | initiate => rfl

/-- UNSIGNED (round 14). A group keeps `numRanks` under `NumRanksCells`. -/
theorem fireGroup_numRanks {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)} (hw : NumRanksCells l.cells)
    (g : FireGroup l a s es final vs) : final.mem.numRanks = s.mem.numRanks := by
  induction g with
  | nil => rfl
  | cons _ _ _ fire _ ih => exact ih.trans (fire_numRanks hw fire)

/-- UNSIGNED (round 14). Writing back a view keeps `numRanks`. -/
theorem setView_numRanks' (σ : DistState) (a : Agent) (b : VeriTile.Triton.BlockState) :
    (σ.setView a b).numRanks = σ.numRanks := by
  cases a <;> rfl

/-- UNSIGNED (round 14). One step of the generated launch from a reachable state with no pending
transfer keeps `numRanks`: a segment by its `confined` footprint field, a group by
`NumRanksCells`. -/
theorem genK24P_step_numRanks (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hw : NumRanksCells env.cells) {s t : Config (Except String Cursor)} {c : Choice}
    (hR : RunReach (genK24NLaunch (plan128 v) env σ₀ C N) s) (hpend : s.pending = [])
    (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) : t.mem.numRanks = s.mem.numRanks := by
  cases st with
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    subst code
    have hFS := genK24P_footprints_reach v env hN hσ hcount (hR.1 _ _ atPC)
    obtain ⟨⟨b, hb⟩, -⟩ := hFS.confined _ _ success
    show mem.numRanks = _
    rw [hb, setView_numRanks']
  | fire atPC owned events =>
    exact fireGroup_numRanks (l := genK24NLaunch (plan128 v) env σ₀ C N) hw events
  | deliver outstanding => rw [hpend] at outstanding; simp at outstanding

/-- UNSIGNED (round 14). **`numRanks` of the final state.** Under `NumRanksCells env.cells`,
every state of every run of the generated launch from `σ` has `σ.numRanks` ranks. -/
theorem genK24P_run_numRanks (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hw : NumRanksCells env.cells) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) :
    f.mem.numRanks = σ.numRanks := by
  suffices ∀ s, RunReach (genK24NLaunch (plan128 v) env σ₀ C N) s → K24Inv v C N σ₀ σ s →
      ∀ {sched f}, Run (genK24NLaunch (plan128 v) env σ₀ C N) s sched f →
        f.mem.numRanks = s.mem.numRanks from
    this _ (runReach_initial _ σ) (k24Inv_initial v env hN hσ σ) run
  intro s hR hK sched f run
  induction run with
  | nil => rfl
  | cons st _ ih =>
    exact (ih (runReach_step hR st) (k24Inv_step v env hcount hK st)).trans
      (genK24P_step_numRanks v env hN hσ hcount hw hR hK.1 st)

/-- UNSIGNED (round 14). **The postcondition at `C = 1` through the value map.** Under
`NumRanksCells env.cells` and `σ.numRanks = N`, every complete run of the generated launch from
`σ` ends in a memory that, read through `natOfIntCell` on the hand control words, meets the unsigned
hand postcondition `AfterNotifyCachedDispatchFrame N σ`. -/
theorem genK24P_post_mapped_c1 (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ 1 N)
      ((genK24NLaunch (plan128 v) env σ₀ 1 N).initial σ) sched f) (hc : Complete f) :
    AfterNotifyCachedDispatchFrame N σ (ctrlNat N f.mem) := by
  have h := genK24P_post_c1 v env hN hσ hcount run hc
  have hz : ∀ s d : Fin N, ∀ slot : Fin 4,
      (ctrlNat N f.mem).cell (ctrlAddr s.val d.val slot) = .of .nat 0 := fun s d slot => by
    rw [ctrlNat_on ⟨s, d, slot, rfl⟩, h.1 s d slot]; exact natOfIntCell_zeroCell _ _ _ _
  refine ⟨(genK24P_run_numRanks v env hN hσ hcount hw run).trans hnum,
    fun s d => ⟨hz s d 0, hz s d 1, hz s d 2, hz s d 3⟩, fun s d => ?_, fun d row j => ?_,
    fun d row j => ?_⟩
  · rw [ctrlNat_off (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_rankPrefixAddr _ _ _ _ slot heq.symm)]
    exact h.2.2.1 s d
  · rw [ctrlNat_off (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_recvTopkIdxAddr _ _ _ _ _ slot heq.symm)]
    exact h.2.2.2.1 d row j
  · rw [ctrlNat_off
      (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_recvTopkWeightAddr _ _ _ _ _ slot heq.symm)]
    exact h.2.2.2.2 d row j

/-- UNSIGNED (round 14). **The postcondition transfer at `C = 1` through the value map.** For
every complete run `f` of the generated launch and every complete run `g` of `repairedK24Launch`
from the same `σ`, the generated final memory read through the value map has `g`'s number of
ranks and agrees with `g`'s memory on every cell outside `barrier_signal` and the thread-local
cells, the hand control words included. -/
theorem genK24P_post_transfer_mapped_c1 (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N : Nat} (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ 1 N)
      ((genK24NLaunch (plan128 v) env σ₀ 1 N).initial σ) sched f) (hc : Complete f)
    {xs : Schedule} {g : Config K24PC}
    (hrun : Run (repairedK24Launch N repairedNotifyVariant)
      ((repairedK24Launch N repairedNotifyVariant).initial σ) xs g) (hg : Complete g) :
    (ctrlNat N f.mem).numRanks = g.mem.numRanks ∧
    ∀ p, p.region ≠ ⟨"barrier_signal"⟩ → (∀ r tx, p.space ≠ .local ⟨r, [0]⟩ tx) →
      (ctrlNat N f.mem).cell p = g.mem.cell p := by
  have hT := genK24P_post_transfer_c1 v env hN hσ hcount hnum run hc hrun hg
  have hM := genK24P_post_mapped_c1 v env hN hσ hcount hw hnum run hc
  refine ⟨hM.1.trans hT.1.1.symm, fun p hw' hl => ?_⟩
  by_cases hp : IsChannelCtrlAddr N p
  · obtain ⟨s, d, slot, rfl⟩ := hp
    obtain ⟨h0, h1, h2, h3⟩ := hM.2.1 s d
    obtain ⟨g0, g1, g2, g3⟩ := hT.1.2.1 s d
    fin_cases slot
    exacts [h0.trans g0.symm, h1.trans g1.symm, h2.trans g2.symm, h3.trans g3.symm]
  · rw [ctrlNat_off hp]; exact hT.2.1 p hp hw' hl

#axiomsClean natOfIntCell_zeroCell
#axiomsClean natOfIntCell_ofNat
#axiomsClean zeroCell_ne_nat0
#axiomsClean ctrlNat_off
#axiomsClean ctrlNat_on
#axiomsClean numRanksCells_notify
#axiomsClean fire_numRanks
#axiomsClean fireGroup_numRanks
#axiomsClean setView_numRanks'
#axiomsClean genK24P_step_numRanks
#axiomsClean genK24P_run_numRanks
#axiomsClean genK24P_post_mapped_c1
#axiomsClean genK24P_post_transfer_mapped_c1

#print axioms natOfIntCell_zeroCell
#print axioms natOfIntCell_ofNat
#print axioms zeroCell_ne_nat0
#print axioms ctrlNat_off
#print axioms ctrlNat_on
#print axioms numRanksCells_notify
#print axioms fire_numRanks
#print axioms fireGroup_numRanks
#print axioms setView_numRanks'
#print axioms genK24P_step_numRanks
#print axioms genK24P_run_numRanks
#print axioms genK24P_post_mapped_c1
#print axioms genK24P_post_transfer_mapped_c1

/-! ## Round 14: the 128-thread clearing block of a rank -/

/-- UNSIGNED (round 14). A step of agent `a` changes no other agent's program state. -/
theorem step_pc_other {P : Type} {l : Launch P} {s t : Config P} {a b : Agent}
    (st : step l s (.agent a) t) (hb : b ≠ a) : t.pc b = s.pc b := by
  cases st with
  | segment => exact Function.update_of_ne hb _ _
  | fire => exact Function.update_of_ne hb _ _

/-- UNSIGNED (round 14). A thread past its clears stays past them across a step of another
agent. -/
theorem pastClears_step_other {l : Launch (Except String Cursor)}
    {s t : Config (Except String Cursor)} {a : Agent} {N r tx : Nat}
    (st : step l s (.agent a) t) (hb : genAgent r tx ≠ a) (h : PastClears N s r tx) :
    PastClears N t r tx := by
  rcases h with h | h | h
  · exact .inl (step_history st _ h)
  · exact .inr (.inl (by rw [step_pc_other st hb]; exact h))
  · exact .inr (.inr (by rw [step_pc_other st hb]; exact h))

/-- UNSIGNED (round 14). The first `k` steps of the clearing block: from a reachable state in
which all 128 threads of rank `r` are ready at their clearing cursor, the threads `0, …, k - 1`
of rank `r` take their clearing steps in order; they are then past their clears, and the other
threads of the rank still hold their program states. -/
theorem genK24P_clear_block_k (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) {r : Nat} (hr : r < N)
    (hready : ∀ tx < 128, ∃ q, f.pc (genAgent r tx) = some (.ready (.ok q)) ∧ Q2 v C N r tx q) :
    ∀ k ≤ 128, ∃ u, Run (genK24NLaunch (plan128 v) env σ₀ C N) f
        ((List.range k).map fun tx => .agent (genAgent r tx)) u ∧
      (∀ tx < k, PastClears N u r tx) ∧
      ∀ tx, k ≤ tx → tx < 128 → u.pc (genAgent r tx) = f.pc (genAgent r tx) := by
  intro k
  induction k with
  | zero => intro _; exact ⟨f, .nil _, fun _ h => absurd h (Nat.not_lt_zero _), fun _ _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨u, ru, hP, hpc⟩ := ih (by omega)
    obtain ⟨q, hq, hQ⟩ := hready k (by omega)
    have hu : u.pc (genAgent r k) = some (.ready (.ok q)) := (hpc k le_rfl (by omega)).trans hq
    obtain ⟨w, st, hw, -⟩ :=
      genK24P_clear_step v env hN hσ hcount (run_append run ru) hr (by omega) hu hQ
    refine ⟨w, ?_, fun tx htx => ?_, fun tx h1 h2 => ?_⟩
    · simp only [List.range_succ, List.map_append, List.map_cons, List.map_nil]
      exact run_append ru (.cons st (.nil _))
    · by_cases he : tx = k
      · subst he; exact hw
      · exact pastClears_step_other st (fun h => he (genAgent_inj h).2) (hP tx (by omega))
    · rw [step_pc_other st (fun h => by have := (genAgent_inj h).2; omega)]
      exact hpc tx (by omega) h2

/-- UNSIGNED (round 14). **The clearing block of a rank.** From a reachable state of the
generated launch in which all 128 threads of rank `r` are ready at their clearing cursor (`Q2`),
the schedule of their 128 clearing steps runs, and afterwards every thread of the rank is past
its clears with its whole share of the four control tensors at `zeroCell`. This is the generated
block of the hand `.zeroCtrl` edge of rank `r`; that all 128 threads reach their clearing cursor
(the `DD:201` group, F21) is a premise here. -/
theorem genK24P_clear_block (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) {r : Nat} (hr : r < N)
    (hready : ∀ tx < 128, ∃ q, f.pc (genAgent r tx) = some (.ready (.ok q)) ∧ Q2 v C N r tx q) :
    ∃ u, Run (genK24NLaunch (plan128 v) env σ₀ C N) f
        ((List.range 128).map fun tx => .agent (genAgent r tx)) u ∧
      ∀ tx < 128, PastClears N u r tx ∧
        ∀ p, ClearedBy v C N r tx p → u.mem.cell p = zeroCell C N r "channel_start_offset" := by
  obtain ⟨u, ru, hP, -⟩ := genK24P_clear_block_k v env hN hσ hcount run hr hready 128 le_rfl
  have hI := genK24P_run_ctrl v env hN hσ hcount (run_append run ru)
  exact ⟨u, ru, fun tx htx => ⟨hP tx htx, fun p hp => hI.1 r tx hr htx (hP tx htx) p hp⟩⟩

#axiomsClean step_pc_other
#axiomsClean pastClears_step_other
#axiomsClean genK24P_clear_block_k
#axiomsClean genK24P_clear_block

#print axioms step_pc_other
#print axioms pastClears_step_other
#print axioms genK24P_clear_block_k
#print axioms genK24P_clear_block

/-! ## CANDIDATE (round 14): a reachable-cursor wrapper launch, prep for owner option (d)

CANDIDATE, NO CLAIM. This section ports the K11 technique (`K11LocalState`, `k11LocalLaunch`,
`k11LocalLaunch_footprints`) to the generated K24 launch. It states no `SoundLaunch` and no
`ImplementsAll` fact about any launch. It does not change `SoundLaunch` or any frozen row.

- `K24RPC`: a program state of the generated launch with the agent that holds it and a proof that
  the agent reaches it (`PCReach`).
- `k24WrapLaunch`: the generated launch over `K24RPC`. A segment of a state that another agent
  holds never runs; the continuation of a group carries the reachability proof when the values
  come from a firing of the generated group, and otherwise stays at the state before the
  segment.
- `k24Wrap_footprints`: the `footprints` field for the wrapper, at every program state.
- `k24Wrap_step_sim`, `k24Wrap_run_sim`: every run of the wrapper is simulated by a run of the
  generated launch with the same machine (memory, history, pending transfers) and related program
  states; so (`k24Wrap_post_mapped_c1`) generated-launch results transfer to the wrapper. -/

section Candidate

/-- CANDIDATE (round 14). A reachable program state of the generated launch. -/
structure K24RPC (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat) where
  owner : Agent
  pc : Except String Cursor
  reach : PCReach (genK24NLaunch (plan128 v) env σ₀ C N) owner (.ready pc)

/-- CANDIDATE (round 14). The segment that never runs. -/
def noRunSeg (a : Agent) : Segment := ⟨a, fun _ => none, fun _ => ∅, fun _ => ∅⟩

theorem noRunSeg_footprintSound (a : Agent) : (noRunSeg a).FootprintSound :=
  ⟨(fun _ _ h => by cases h), (fun _ _ h => by cases h),
    (fun _ _ _ _ => ⟨rfl, rfl, fun _ h => by cases h⟩)⟩

open Classical in
/-- CANDIDATE (round 14). The wrapper program of agent `a`. -/
noncomputable def k24WrapProg (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat)
    (a : Agent) : AgentProgram (K24RPC v env σ₀ C N) where
  segment s := if s.owner = a then
    ((genK24NLaunch (plan128 v) env σ₀ C N).program a).segment s.pc else noRunSeg a
  next s σ := if ho : s.owner = a then
      match hn : ((genK24NLaunch (plan128 v) env σ₀ C N).program a).next s.pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t fun vs =>
          if hf : ∃ m f, FireGroup (genK24NLaunch (plan128 v) env σ₀ C N) a m (h :: t) f vs then
            ⟨a, k vs, .fire (.next (ho ▸ s.reach) (by rw [hn]; rfl))
              hf.choose_spec.choose_spec⟩
          else s
    else .finish

/-- CANDIDATE (round 14). **The wrapper launch**: the generated launch over `K24RPC`. Since round 23
(after #2946) it is built over the nested-walk launch `genK24NLaunch`, the generated program before
#2946; runs of the generated launch `genK24PLaunch` reach it through `k24GenU_to_wrap_sim` (round 24:
`K24NoLoopReach` is proved, `genK24N_noLoopReach`). -/
noncomputable def k24WrapLaunch (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N : Nat) : Launch (K24RPC v env σ₀ C N) where
  program := k24WrapProg v env σ₀ C N
  start a := match h : (genK24NLaunch (plan128 v) env σ₀ C N).start a with
    | some pc => some ⟨a, pc, .start h⟩
    | none => none
  symm := (genK24NLaunch (plan128 v) env σ₀ C N).symm
  reach := (genK24NLaunch (plan128 v) env σ₀ C N).reach
  gridRank := (genK24NLaunch (plan128 v) env σ₀ C N).gridRank
  abstractInitial := (genK24NLaunch (plan128 v) env σ₀ C N).abstractInitial
  roster := (genK24NLaunch (plan128 v) env σ₀ C N).roster
  cells := (genK24NLaunch (plan128 v) env σ₀ C N).cells

theorem k24Wrap_segment_own {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {a : Agent} {q : K24RPC v env σ₀ C N} (ho : q.owner = a) :
    ((k24WrapLaunch v env σ₀ C N).program a).segment q =
      ((genK24NLaunch (plan128 v) env σ₀ C N).program a).segment q.pc := by
  show (if q.owner = a then _ else _) = _
  rw [if_pos ho]

theorem k24Wrap_segment_not {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {a : Agent} {q : K24RPC v env σ₀ C N} (ho : ¬ q.owner = a) :
    ((k24WrapLaunch v env σ₀ C N).program a).segment q = noRunSeg a := by
  show (if q.owner = a then _ else _) = _
  rw [if_neg ho]

/-- CANDIDATE (round 14). **The `footprints` field for the wrapper**, at every agent and every
program state: a state its agent holds is reachable (`genK24P_footprints_reach`); any other
state has the segment that never runs. -/
theorem k24Wrap_footprints (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) :
    ∀ a pc, (((k24WrapLaunch v env σ₀ C N).program a).segment pc).FootprintSound := by
  intro a s
  by_cases ho : s.owner = a
  · rw [k24Wrap_segment_own ho]
    have h := genK24P_footprints_reach v env hN hσ hcount s.reach
    rw [ho] at h
    exact h
  · rw [k24Wrap_segment_not ho]; exact noRunSeg_footprintSound a

/-- CANDIDATE (round 14). The relation between a wrapper program state and a generated one held
by agent `a`: the same ready state, or the same group whose continuations agree on every value
list a firing of the generated group returns. -/
def K24CurRel (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat) (a : Agent) :
    VeriTile.Dist.Cursor (K24RPC v env σ₀ C N) → VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready s, .ready p => s.pc = p
  | .waiting h t k, .waiting h' t' k' => h = h' ∧ t = t' ∧ ∀ vs,
      (∃ m f, FireGroup (genK24NLaunch (plan128 v) env σ₀ C N) a m (h :: t) f vs) →
        (k vs).pc = k' vs
  | _, _ => False

/-- CANDIDATE (round 14). Related configurations: the same machine, and related program states. -/
def K24CfgRel (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat)
    (s : Config (K24RPC v env σ₀ C N)) (s' : Config (Except String Cursor)) : Prop :=
  s.toMachine = s'.toMachine ∧ ∀ a, Option.Rel (K24CurRel v env σ₀ C N a) (s.pc a) (s'.pc a)

theorem k24Wrap_fire {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {s : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding}
    {w : Option VeriTile.Triton.MemCell} (f : Fire (k24WrapLaunch v env σ₀ C N) s x mem pend w) :
    Fire (genK24NLaunch (plan128 v) env σ₀ C N) s x mem pend w := by
  cases f with
  | load a p m => exact .load a p m
  | store a p m u => exact .store a p m u
  | update a p m g => exact .update a p m g
  | fence a m => exact .fence a m
  | wait a c cmp n m old read enabled => exact .wait a c cmp n m old read enabled
  | bump a b old read => exact .bump a b old read
  | discardAdd a p n m old read => exact .discardAdd a p n m old read
  | initiate a t sizes => exact .initiate a t sizes

theorem k24Wrap_fireGroup {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {a : Agent} {s final : Machine} {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup (k24WrapLaunch v env σ₀ C N) a s es final vs) :
    FireGroup (genK24NLaunch (plan128 v) env σ₀ C N) a s es final vs := by
  induction g with
  | nil => exact .nil _
  | cons access available ordered fire _ ih =>
    exact .cons access available ordered (k24Wrap_fire fire) ih

theorem k24Wrap_next_rel {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {a : Agent} {q : K24RPC v env σ₀ C N} (ho : q.owner = a) (σ : DistState) :
    Option.Rel (K24CurRel v env σ₀ C N a)
      (((k24WrapLaunch v env σ₀ C N).program a).next q σ).cursor
      (((genK24NLaunch (plan128 v) env σ₀ C N).program a).next q.pc σ).cursor := by
  show Option.Rel _ (Next.cursor (if ho : q.owner = a then _ else _)) _
  rw [dif_pos ho]
  split
  · rename_i hn; rw [hn]; exact .none
  · rename_i h t k hn
    simp only [hn, Next.cursor]
    refine .some ⟨rfl, rfl, fun vs hf => ?_⟩
    simp only [dif_pos hf]

/-- CANDIDATE (round 15, #2804 F21). **`SoundLaunch.groups` for the wrapper.** Every group of
the wrapper launch, at every program state, is a group of the generated launch at a reachable
program state, so a singleton (`genK24P_groups_reach`): a `CASGroup` whose member's actor is the
emitting agent. -/
theorem k24Wrap_groups (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) :
    ∀ a q σ h t k, ((k24WrapLaunch v env σ₀ C N).program a).next q σ = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a q σ h t k hn
  by_cases ho : q.owner = a
  · change (if ho : q.owner = a then _ else _) = _ at hn
    rw [dif_pos ho] at hn
    split at hn
    · cases hn
    · rename_i h' t' k' hn2
      injection hn with e1 e2
      subst e1 e2
      have hreach : PCReach (genK24NLaunch (plan128 v) env σ₀ C N) a (.waiting h' t' k') :=
        .next (ho ▸ q.reach) (by rw [hn2]; rfl)
      exact (genK24P_groups_reach v env hN hσ hcount hreach).2
  · change (if ho : q.owner = a then _ else _) = _ at hn
    rw [dif_neg ho] at hn
    cases hn

theorem optionRel_some {α β : Type} {r : α → β → Prop} {x : α} {y : Option β}
    (h : Option.Rel r (some x) y) : ∃ y', y = some y' ∧ r x y' := by
  cases h with
  | some h => exact ⟨_, rfl, h⟩

theorem optionRel_none {α β : Type} {r : α → β → Prop} {y : Option β}
    (h : Option.Rel r none y) : y = none := by
  cases h; rfl

/-- CANDIDATE (round 14). **One step of the wrapper is simulated by one step of the generated
launch** from a related configuration, to a related configuration. -/
theorem k24Wrap_step_sim {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {s t : Config (K24RPC v env σ₀ C N)} {s' : Config (Except String Cursor)} {c : Choice}
    (hR : K24CfgRel v env σ₀ C N s s') (st : step (k24WrapLaunch v env σ₀ C N) s c t) :
    ∃ t', step (genK24NLaunch (plan128 v) env σ₀ C N) s' c t' ∧ K24CfgRel v env σ₀ C N t t' := by
  obtain ⟨⟨m, hi, pe⟩, pc⟩ := s
  obtain ⟨⟨m', hi', pe'⟩, pc'⟩ := s'
  obtain ⟨hm, hpc⟩ := hR
  simp only [Machine.mk.injEq] at hm
  obtain ⟨rfl, rfl, rfl⟩ := hm
  cases st with
  | segment atPC code owner access success =>
    rename_i a q seg mem
    subst code
    obtain ⟨c', hc', hr⟩ := optionRel_some (atPC ▸ hpc a)
    cases c' with
    | waiting => exact hr.elim
    | ready p =>
      change q.pc = p at hr
      subst hr
      by_cases ho : q.owner = a
      · rw [k24Wrap_segment_own ho] at owner access success ⊢
        refine ⟨_, .segment hc' rfl owner access success, ?_, fun b => ?_⟩
        · rfl
        · by_cases hb : b = a
          · subst hb
            simp only [Function.update_self]
            exact k24Wrap_next_rel ho m
          · simp only [Function.update_of_ne hb]
            exact hpc b
      · simp only [k24WrapLaunch, k24WrapProg, if_neg ho, noRunSeg] at success
        cases success
  | fire atPC owned events =>
    rename_i a hh tt kW final values
    obtain ⟨c', hc', hr⟩ := optionRel_some (atPC ▸ hpc a)
    cases c' with
    | ready => exact hr.elim
    | waiting h' t' kL =>
      obtain ⟨rfl, rfl, hk⟩ := hr
      have ev := k24Wrap_fireGroup events
      refine ⟨_, .fire hc' owned ev, rfl, fun b => ?_⟩
      by_cases hb : b = a
      · subst hb
        simp only [Function.update_self]
        exact .some (hk values ⟨_, _, ev⟩)
      · simp only [Function.update_of_ne hb]
        exact hpc b
  | deliver outstanding bound counter ordered disjointSignal access free =>
    exact ⟨_, .deliver outstanding bound counter ordered disjointSignal access free, rfl, hpc⟩

/-- CANDIDATE (round 14). The two initial configurations are related. -/
theorem k24Wrap_initial_rel (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat)
    (σ : DistState) :
    K24CfgRel v env σ₀ C N ((k24WrapLaunch v env σ₀ C N).initial σ)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) := by
  refine ⟨rfl, fun a => ?_⟩
  simp only [Launch.initial]
  unfold k24WrapLaunch
  dsimp only
  split
  · rename_i pc h; simp only [h, Option.map_some]; exact .some rfl
  · rename_i h; simp only [h, Option.map_none]; exact .none

/-- CANDIDATE (round 14). **Every run of the wrapper is simulated by a run of the generated
launch** with the same schedule, ending in a related configuration. -/
theorem k24Wrap_run_sim {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {s f : Config (K24RPC v env σ₀ C N)} {s' : Config (Except String Cursor)} {xs : Schedule}
    (hR : K24CfgRel v env σ₀ C N s s') (run : Run (k24WrapLaunch v env σ₀ C N) s xs f) :
    ∃ f', Run (genK24NLaunch (plan128 v) env σ₀ C N) s' xs f' ∧ K24CfgRel v env σ₀ C N f f' := by
  induction run generalizing s' with
  | nil => exact ⟨_, .nil _, hR⟩
  | cons st _ ih =>
    obtain ⟨t', st', hR'⟩ := k24Wrap_step_sim hR st
    obtain ⟨f', r', hf⟩ := ih hR'
    exact ⟨f', .cons st' r', hf⟩

/-- CANDIDATE (round 14). A related configuration of a complete one is complete. -/
theorem k24Wrap_complete {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {f : Config (K24RPC v env σ₀ C N)} {f' : Config (Except String Cursor)}
    (hR : K24CfgRel v env σ₀ C N f f') (hc : Complete f) : Complete f' := by
  refine ⟨fun a => ?_, ?_⟩
  · have h := hR.2 a
    rw [hc.1 a] at h
    exact optionRel_none h
  · have : f'.pending = f.pending := by rw [hR.1]
    rw [this]; exact hc.2

/-- CANDIDATE (round 14). Example of the transfer: the postcondition through the value map
(`genK24P_post_mapped_c1`) holds for every complete run of the wrapper. -/
theorem k24Wrap_post_mapped_c1 (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N) {sched : Schedule}
    {f : Config (K24RPC v env σ₀ 1 N)}
    (run : Run (k24WrapLaunch v env σ₀ 1 N) ((k24WrapLaunch v env σ₀ 1 N).initial σ) sched f)
    (hc : Complete f) : AfterNotifyCachedDispatchFrame N σ (ctrlNat N f.mem) := by
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim (k24Wrap_initial_rel v env σ₀ 1 N σ) run
  have hm : f.mem = f'.mem := congrArg Machine.mem hR.1
  rw [hm]
  exact genK24P_post_mapped_c1 v env hN hσ hcount hw hnum run' (k24Wrap_complete hR hc)

end Candidate

#axiomsClean noRunSeg_footprintSound
#axiomsClean k24Wrap_footprints
#axiomsClean k24Wrap_fire
#axiomsClean k24Wrap_fireGroup
#axiomsClean k24Wrap_segment_own
#axiomsClean k24Wrap_next_rel
#axiomsClean optionRel_some
#axiomsClean optionRel_none
#axiomsClean k24Wrap_segment_not
#axiomsClean k24Wrap_step_sim
#axiomsClean k24Wrap_initial_rel
#axiomsClean k24Wrap_run_sim
#axiomsClean k24Wrap_complete
#axiomsClean k24Wrap_post_mapped_c1
#axiomsClean k24Wrap_groups

#print axioms noRunSeg_footprintSound
#print axioms k24Wrap_footprints
#print axioms k24Wrap_fire
#print axioms k24Wrap_fireGroup
#print axioms k24Wrap_segment_own
#print axioms k24Wrap_next_rel
#print axioms optionRel_some
#print axioms optionRel_none
#print axioms k24Wrap_segment_not
#print axioms k24Wrap_step_sim
#print axioms k24Wrap_initial_rel
#print axioms k24Wrap_run_sim
#print axioms k24Wrap_complete
#print axioms k24Wrap_post_mapped_c1
#print axioms k24Wrap_groups

/-! ## Round 16: the generated control words in the fold (UNSIGNED)

`genK24P_fold_ctrl` states the hand control words of a rank whose folded image is past
`.zeroCtrl`. `genK24P_pastClears_of_img` shows that such a rank has all 128 threads past their
clears, so the run invariant `genK24P_run_ctrl` gives the generated cells too
(`genK24P_ctrl_mem`, for `0 < C`); `genK24P_fold_ctrl_mem` states both sides together. -/

/-- UNSIGNED (round 16). A thread whose hand image is past `.zeroCtrl` is past its clears. -/
theorem genK24P_pastClears_of_img (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (h1 : 1 ≤ chainPos (handImg N f r tx)) :
    PastClears N f r tx := by
  obtain ⟨-, -, hinv⟩ := genK24P_run_inv v env hN hσ hcount run
  have hI := hinv r tx hr htx
  by_cases hn : f.pc (genAgent r tx) = none
  · exact .inr (.inr hn)
  by_cases hrel : Occurrence.issued (genAgent r tx) (relHead N r tx) ∈ f.history
  · exact .inl hrel
  have htok : tokR r tx ∉ f.history := by
    intro ht
    apply hrel
    unfold relHead
    split
    · exact genK24P_rel_xrel v env hN hσ hcount run hr ‹_› htx ht
    · exact ht
  obtain ⟨k, hk⟩ : ∃ k, f.pc (genAgent r tx) = some (.waiting (eRel r tx) [] k) := by
    by_contra hno
    unfold handImg handPC at h1
    rw [if_neg hn, if_neg htok, if_neg hno] at h1
    simp [chainPos] at h1
  have hs := pre_of_not_head hI hrel hk
  generalize hc : (VeriTile.Dist.Cursor.waiting (eRel r tx) [] k :
    VeriTile.Dist.Cursor (Except String Cursor)) = c at hs
  cases hs with
  | start => cases hc
  | arr _ => exact absurd (VeriTile.Dist.Cursor.waiting.inj hc).1.symm (other_ne (N := N) (.inl rfl)).1
  | q1 _ _ => cases hc
  | wait1 _ =>
    exact absurd (VeriTile.Dist.Cursor.waiting.inj hc).1.symm (other_ne (.inr (.inl rfl))).1
  | q2 _ _ => cases hc
  | wrel _ _ => exact absurd (VeriTile.Dist.Cursor.waiting.inj hc).1 (eRel_ne_xRel N r tx)
  | rel hle _ =>
    refine .inr (.inl ⟨[], k, ?_⟩)
    rw [hk]
    simp [relHead, Nat.not_lt.2 hle]

/-- UNSIGNED (round 16). **The generated control words of a rank past `.zeroCtrl`.** For `0 < C`,
in every state of every run, a rank whose folded image is past `.zeroCtrl` has every generated
control cell `ctrlAddr s r slot`, `s < N`, at `zeroCell`. -/
theorem genK24P_ctrl_mem (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    (hC : 0 < C) {r : Nat} (hr : r < N) (h1 : 1 ≤ rankPos N f r) {s : Nat} (hs : s < N)
    (slot : Fin 4) : f.mem.cell (ctrlAddr s r slot) = zeroCell C N r "channel_start_offset" := by
  have htx : s / v % 128 < 128 := Nat.mod_lt _ (by decide)
  refine (genK24P_run_ctrl v env hN hσ hcount run).1 r _ hr htx
    (genK24P_pastClears_of_img v env hN hσ hcount run hr htx (h1.trans (rankPos_le N f r htx))) _
    ⟨slotRegion slot, ?_, genK24P_hand_store_owner hC hs slot⟩
  fin_cases slot <;> simp [slotRegion, ctrlRegions]

/-- UNSIGNED (round 16). **`genK24P_fold_ctrl` with the generated side** (for `0 < C`): in the
hand run of the fold, a rank past `.zeroCtrl` has every hand control word at `.of .nat 0`, and
the same cell of the generated final memory holds `zeroCell`. -/
theorem genK24P_fold_ctrl_mem (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N))
    {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) (hC : 0 < C) :
    ∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g ∧
      (∀ r : Fin N, g.pc (notifyAgent r) = some (.ready (posPC (rankPos N f r.val)))) ∧
      (∀ p, ¬ IsChannelCtrlAddr N p → g.mem.cell p = σ.cell p) ∧
      ∀ r : Fin N, 1 ≤ rankPos N f r.val → ∀ (s : Fin N) (slot : Fin 4),
        g.mem.cell (ctrlAddr s.val r.val slot) = .of .nat 0 ∧
        f.mem.cell (ctrlAddr s.val r.val slot) = zeroCell C N r.val "channel_start_offset" ∧
        (ctrlView C N r.val (slotRegion slot)).addrAt [0, s.val] = ctrlAddr s.val r.val slot := by
  obtain ⟨xs, g, hrun, hg, hfr, hc⟩ := genK24P_fold_ctrl v env hN hσ hcount hinit hsym run
  exact ⟨xs, g, hrun, hg, hfr, fun r h1 s slot => ⟨(hc r h1 s slot).1,
    genK24P_ctrl_mem v env hN hσ hcount run hC r.isLt h1 s.isLt slot, (hc r h1 s slot).2⟩⟩

#axiomsClean genK24P_pastClears_of_img
#axiomsClean genK24P_ctrl_mem
#axiomsClean genK24P_fold_ctrl_mem

#print axioms genK24P_pastClears_of_img
#print axioms genK24P_ctrl_mem
#print axioms genK24P_fold_ctrl_mem

/-! ## CANDIDATE (round 16, owner option (d)): the wrapper's other fields, the reverse simulation

CANDIDATE (owner option (d)), NO CLAIM. These theorems prepare owner option (d) while the owner
decides how `SoundLaunch.footprints` and `groups` are met at cursors no agent reaches. They state
each remaining field of `SoundLaunch`, and `DRF` and `¬ Fault`, for the wrapper `k24WrapLaunch`
separately. They do not assemble `SoundLaunch`, `Safe` or `ImplementsAll` for any launch, and they
change no signed statement or frozen definition.

- `K24OwnCur`, `K24Own`: every cursor of agent `a` in a wrapper configuration is held by `a`
  (`k24Wrap_initial_own`, `k24Wrap_step_own`, `k24Wrap_run_own`).
- The fields `localNext`, `pidLength`, `nestedPath`, `uniqueThreadPath` and `rosters` for the
  wrapper, from the generated-launch fields and the forward simulation `k24Wrap_run_sim`.
- `k24Wrap_drf`: the wrapper is DRF from every state (forward simulation and `genK24P_drf`).
- The reverse simulation: `k24Wrap_step_rev`, `k24Wrap_run_rev` and `k24Wrap_run_rev_initial`
  (every generated run from a related configuration is matched by a wrapper run with the same
  schedule and machine).
- `k24Wrap_fault_transfer` and `k24Wrap_not_fault`: a fault of a reachable wrapper configuration
  is a fault of the related generated one, so no wrapper run ends in a fault.
- `k24Wrap_completes`: the converse transfer of `genK24P_completes`, through the reverse
  simulation. -/

section Candidate16

/-- CANDIDATE (owner option (d)). A cursor of agent `a` is held by `a`: a ready state whose owner is
`a`, or a group each of whose continuations has owner `a`. -/
def K24OwnCur (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat) (a : Agent) :
    VeriTile.Dist.Cursor (K24RPC v env σ₀ C N) → Prop
  | .ready q => q.owner = a
  | .waiting _ _ k => ∀ vs, (k vs).owner = a

/-- CANDIDATE (owner option (d)). Every cursor of a wrapper configuration is held by its agent. -/
def K24Own (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat)
    (s : Config (K24RPC v env σ₀ C N)) : Prop :=
  ∀ a c, s.pc a = some c → K24OwnCur v env σ₀ C N a c

theorem k24Wrap_next_own {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {a : Agent} {q : K24RPC v env σ₀ C N} (ho : q.owner = a) (σ : DistState) :
    ∀ c, (((k24WrapLaunch v env σ₀ C N).program a).next q σ).cursor = some c →
      K24OwnCur v env σ₀ C N a c := by
  intro c hc
  change Next.cursor (if ho : q.owner = a then _ else _) = _ at hc
  rw [dif_pos ho] at hc
  split at hc
  · simp [Next.cursor] at hc
  · simp only [Next.cursor, Option.some.injEq] at hc
    subst hc
    intro vs
    dsimp only
    split
    · rfl
    · exact ho

theorem k24Wrap_initial_own (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat)
    (σ : DistState) : K24Own v env σ₀ C N ((k24WrapLaunch v env σ₀ C N).initial σ) := by
  intro a c hc
  simp only [Launch.initial] at hc
  unfold k24WrapLaunch at hc
  dsimp only at hc
  split at hc
  · simp only [Option.map_some, Option.some.injEq] at hc
    subst hc; rfl
  · simp at hc

theorem k24Wrap_step_own {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {s t : Config (K24RPC v env σ₀ C N)} {c : Choice} (hO : K24Own v env σ₀ C N s)
    (st : step (k24WrapLaunch v env σ₀ C N) s c t) : K24Own v env σ₀ C N t := by
  cases st with
  | segment atPC code owner access success =>
    rename_i a q seg mem
    subst code
    intro b c hc
    by_cases hb : b = a
    · subst hb
      simp only [Function.update_self] at hc
      exact k24Wrap_next_own (hO _ _ atPC) _ _ hc
    · simp only [Function.update_of_ne hb] at hc
      exact hO b c hc
  | fire atPC owned events =>
    rename_i a hh tt kW final values
    intro b c hc
    by_cases hb : b = a
    · subst hb
      simp only [Function.update_self, Option.some.injEq] at hc
      subst hc
      exact hO _ _ atPC values
    · simp only [Function.update_of_ne hb] at hc
      exact hO b c hc
  | deliver outstanding bound counter ordered disjointSignal access free =>
    exact fun b c hc => hO b c hc

theorem k24Wrap_run_own {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {s f : Config (K24RPC v env σ₀ C N)} {xs : Schedule} (hO : K24Own v env σ₀ C N s)
    (run : Run (k24WrapLaunch v env σ₀ C N) s xs f) : K24Own v env σ₀ C N f := by
  induction run with
  | nil => exact hO
  | cons st _ ih => exact ih (k24Wrap_step_own hO st)

/-- CANDIDATE (owner option (d)). **The `localNext` field for the wrapper.** -/
theorem k24Wrap_localNext (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat) :
    ∀ a, ((k24WrapLaunch v env σ₀ C N).program a).NextLocal := by
  intro a q σ τ hag hloc
  by_cases ho : q.owner = a
  · rw [k24Wrap_segment_own ho] at hag hloc
    have he := genK24P_localNext (plan128 v) env σ₀ C N a q.pc σ τ hag hloc
    show (if ho : q.owner = a then _ else _) = (if ho : q.owner = a then _ else _)
    rw [dif_pos ho, dif_pos ho]
    split
    · rename_i hn1
      split
      · rfl
      · rename_i h t k hn2
        rw [hn1, hn2] at he; cases he
    · rename_i h t k hn1
      split
      · rename_i hn2
        rw [hn1, hn2] at he; cases he
      · rename_i h' t' k' hn2
        rw [hn1, hn2] at he
        cases he
        rfl
  · show (if ho : q.owner = a then _ else _) = (if ho : q.owner = a then _ else _)
    rw [dif_neg ho, dif_neg ho]

theorem k24Wrap_start_isSome (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat)
    (a : Agent) : ((k24WrapLaunch v env σ₀ C N).start a).isSome =
      ((genK24NLaunch (plan128 v) env σ₀ C N).start a).isSome := by
  unfold k24WrapLaunch
  dsimp only
  split
  · rename_i pc h; simp [h]
  · rename_i h; simp [h]

/-- CANDIDATE (owner option (d)). **The `pidLength` field for the wrapper**, under `K24GridRank`. -/
theorem k24Wrap_pidLength (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) {C N : Nat}
    (hg : K24GridRank env N) :
    ∀ a c, ((k24WrapLaunch v env σ₀ C N).start a).isSome → a.cta? = some c →
      c.pid.length = (k24WrapLaunch v env σ₀ C N).gridRank c.rank := by
  intro a c hs hc
  rw [k24Wrap_start_isSome] at hs
  exact genK24P_pidLength v env σ₀ hg a c hs hc

/-- CANDIDATE (owner option (d)). **The `nestedPath` field for the wrapper.** -/
theorem k24Wrap_nestedPath (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) :
    ∀ s sched f, Run (k24WrapLaunch v env σ₀ C N) ((k24WrapLaunch v env σ₀ C N).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f run
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim (k24Wrap_initial_rel v env σ₀ C N s) run
  rw [show f.history = f'.history from congrArg Machine.history hR.1]
  exact genK24P_nestedPath v env hN hσ hcount s sched f' run'

/-- CANDIDATE (owner option (d)). **The `uniqueThreadPath` field for the wrapper.** -/
theorem k24Wrap_uniqueThreadPath (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) :
    ∀ s sched f, Run (k24WrapLaunch v env σ₀ C N) ((k24WrapLaunch v env σ₀ C N).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f run
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim (k24Wrap_initial_rel v env σ₀ C N s) run
  rw [show f.history = f'.history from congrArg Machine.history hR.1]
  exact genK24P_uniqueThreadPath v env hN hσ hcount s sched f' run'

/-- CANDIDATE (owner option (d)). **The `rosters` field for the wrapper**, under the same named
premises `K24Roster` and `K24CounterInit` as `genK24P_rosters` (the wrapper has the generated
launch's `roster` and `abstractInitial`). -/
theorem k24Wrap_rosters (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hro : K24Roster N (genK24NLaunch (plan128 v) env σ₀ C N))
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N)) :
    ∀ σ sched f, Run (k24WrapLaunch v env σ₀ C N) ((k24WrapLaunch v env σ₀ C N).initial σ) sched f →
      RosterDiscipline (k24WrapLaunch v env σ₀ C N) f.trace := by
  intro σ sched f run
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim (k24Wrap_initial_rel v env σ₀ C N σ) run
  rw [show f.trace = f'.trace from congrArg Machine.trace hR.1]
  exact genK24P_rosters v env hN hσ hcount hro hinit σ sched f' run'

/-- CANDIDATE (owner option (d)). **`DRF` for the wrapper** from every state: every wrapper run
has the history of a generated run (`k24Wrap_run_sim`), and the wrapper has the generated
launch's `reach`, `roster` and `abstractInitial`, so its `DataRace` is the generated one. -/
theorem k24Wrap_drf (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (σ : DistState) :
    DRF (k24WrapLaunch v env σ₀ C N) σ := by
  intro sched f run hrace
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim (k24Wrap_initial_rel v env σ₀ C N σ) run
  rw [show f.history = f'.history from congrArg Machine.history hR.1] at hrace
  exact genK24P_drf v env hN hσ hcount σ sched f' run' hrace

theorem k24Gen_fire {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {s : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding}
    {w : Option VeriTile.Triton.MemCell} (f : Fire (genK24NLaunch (plan128 v) env σ₀ C N) s x mem pend w) :
    Fire (k24WrapLaunch v env σ₀ C N) s x mem pend w := by
  cases f with
  | load a p m => exact .load a p m
  | store a p m u => exact .store a p m u
  | update a p m g => exact .update a p m g
  | fence a m => exact .fence a m
  | wait a c cmp n m old read enabled => exact .wait a c cmp n m old read enabled
  | bump a b old read => exact .bump a b old read
  | discardAdd a p n m old read => exact .discardAdd a p n m old read
  | initiate a t sizes => exact .initiate a t sizes

theorem k24Gen_fireGroup {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {a : Agent} {s final : Machine} {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup (genK24NLaunch (plan128 v) env σ₀ C N) a s es final vs) :
    FireGroup (k24WrapLaunch v env σ₀ C N) a s es final vs := by
  induction g with
  | nil => exact .nil _
  | cons access available ordered fire _ ih =>
    exact .cons access available ordered (k24Gen_fire fire) ih

theorem optionRel_some_r {α β : Type} {r : α → β → Prop} {x : Option α} {y : β}
    (h : Option.Rel r x (some y)) : ∃ x', x = some x' ∧ r x' y := by
  cases h with
  | some h => exact ⟨_, rfl, h⟩

theorem optionRel_none_iff {α β : Type} {r : α → β → Prop} {x : Option α} {y : Option β}
    (h : Option.Rel r x y) : x = none ↔ y = none := by
  cases h <;> simp

/-- CANDIDATE (owner option (d)). **The reverse simulation, one step.** From related
configurations whose wrapper cursors are held by their agents, every step of the generated
launch is matched by a step of the wrapper with the same choice, to related configurations. -/
theorem k24Wrap_step_rev {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {s : Config (K24RPC v env σ₀ C N)} {s' t' : Config (Except String Cursor)} {c : Choice}
    (hR : K24CfgRel v env σ₀ C N s s') (hO : K24Own v env σ₀ C N s)
    (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s' c t') :
    ∃ t, step (k24WrapLaunch v env σ₀ C N) s c t ∧ K24CfgRel v env σ₀ C N t t' ∧
      K24Own v env σ₀ C N t := by
  obtain ⟨⟨m, hi, pe⟩, pc⟩ := s
  obtain ⟨⟨m', hi', pe'⟩, pc'⟩ := s'
  obtain ⟨hm, hpc⟩ := hR
  simp only [Machine.mk.injEq] at hm
  obtain ⟨rfl, rfl, rfl⟩ := hm
  cases st with
  | segment atPC code owner access success =>
    rename_i a p seg mem
    subst code
    have hr := hpc a
    rw [atPC] at hr
    obtain ⟨c, hc, hr'⟩ := optionRel_some_r hr
    cases c with
    | waiting => exact hr'.elim
    | ready q =>
      change q.pc = p at hr'
      subst hr'
      have ho : q.owner = a := hO a _ hc
      have st' : step (k24WrapLaunch v env σ₀ C N) ⟨⟨m, hi, pe⟩, pc⟩ (.agent a) _ :=
        .segment (seg := ((genK24NLaunch (plan128 v) env σ₀ C N).program a).segment q.pc) hc
          (k24Wrap_segment_own ho).symm owner access success
      refine ⟨_, st', ⟨rfl, fun b => ?_⟩, k24Wrap_step_own hO st'⟩
      by_cases hb : b = a
      · subst hb
        simp only [Function.update_self]
        exact k24Wrap_next_rel ho m
      · simp only [Function.update_of_ne hb]
        exact hpc b
  | fire atPC owned events =>
    rename_i a hh tt kL final values
    have hr := hpc a
    rw [atPC] at hr
    obtain ⟨c, hc, hr'⟩ := optionRel_some_r hr
    cases c with
    | ready => exact hr'.elim
    | waiting h' t' kW =>
      obtain ⟨rfl, rfl, hk⟩ := hr'
      have st' : step (k24WrapLaunch v env σ₀ C N) ⟨⟨m, hi, pe⟩, pc⟩ (.agent a) _ :=
        .fire hc owned (k24Gen_fireGroup events)
      refine ⟨_, st', ⟨rfl, fun b => ?_⟩, k24Wrap_step_own hO st'⟩
      by_cases hb : b = a
      · subst hb
        simp only [Function.update_self]
        exact .some (hk values ⟨_, _, events⟩)
      · simp only [Function.update_of_ne hb]
        exact hpc b
  | deliver outstanding bound counter ordered disjointSignal access free =>
    exact ⟨_, .deliver outstanding bound counter ordered disjointSignal access free, ⟨rfl, hpc⟩,
      fun b c hc => hO b c hc⟩

/-- CANDIDATE (owner option (d)). **The reverse simulation.** Every run of the generated launch
from a configuration related to a wrapper configuration held by its agents is matched by a
wrapper run with the same schedule, ending in a related configuration. -/
theorem k24Wrap_run_rev {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {s : Config (K24RPC v env σ₀ C N)} {s' f' : Config (Except String Cursor)} {xs : Schedule}
    (hR : K24CfgRel v env σ₀ C N s s') (hO : K24Own v env σ₀ C N s)
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N) s' xs f') :
    ∃ f, Run (k24WrapLaunch v env σ₀ C N) s xs f ∧ K24CfgRel v env σ₀ C N f f' ∧
      K24Own v env σ₀ C N f := by
  induction run generalizing s with
  | nil => exact ⟨_, .nil _, hR, hO⟩
  | cons st _ ih =>
    obtain ⟨t, st', hR', hO'⟩ := k24Wrap_step_rev hR hO st
    obtain ⟨f, r, hf, hOf⟩ := ih hR' hO'
    exact ⟨f, .cons st' r, hf, hOf⟩

/-- CANDIDATE (owner option (d)). **The reverse simulation from the start**: every generated run
from the initial configuration of a state is matched by a wrapper run from the wrapper's initial
configuration of that state. -/
theorem k24Wrap_run_rev_initial (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat)
    {σ : DistState} {xs : Schedule} {f' : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) xs f') :
    ∃ f, Run (k24WrapLaunch v env σ₀ C N) ((k24WrapLaunch v env σ₀ C N).initial σ) xs f ∧
      K24CfgRel v env σ₀ C N f f' := by
  obtain ⟨f, r, hf, -⟩ :=
    k24Wrap_run_rev (k24Wrap_initial_rel v env σ₀ C N σ) (k24Wrap_initial_own v env σ₀ C N σ) run
  exact ⟨f, r, hf⟩

theorem k24Wrap_complete_rev {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {f : Config (K24RPC v env σ₀ C N)} {f' : Config (Except String Cursor)}
    (hR : K24CfgRel v env σ₀ C N f f') (hc : Complete f') : Complete f := by
  refine ⟨fun a => (optionRel_none_iff (hR.2 a)).2 (hc.1 a), ?_⟩
  rw [show f.pending = f'.pending from congrArg Machine.pending hR.1]
  exact hc.2

theorem k24Wrap_running {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {f : Config (K24RPC v env σ₀ C N)} {f' : Config (Except String Cursor)}
    (hR : K24CfgRel v env σ₀ C N f f') : f.Running = f'.Running := by
  funext c t
  apply propext
  simp only [Config.Running, ne_eq,
    show ∀ a, f.pc a = none ↔ f'.pc a = none from fun a => optionRel_none_iff (hR.2 a)]

/-- CANDIDATE (owner option (d)). **A wrapper fault is a generated fault.** A fault of a wrapper
configuration held by its agents is a fault of every related generated configuration: an agent
with no wrapper step has no generated step (`k24Wrap_step_rev`), a group the generated launch
blocks the wrapper blocks too, and the pending transfers, liveness and counters agree. -/
theorem k24Wrap_fault_transfer {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {f : Config (K24RPC v env σ₀ C N)} {f' : Config (Except String Cursor)}
    (hR : K24CfgRel v env σ₀ C N f f') (hO : K24Own v env σ₀ C N f)
    (hf : Fault (k24WrapLaunch v env σ₀ C N) f) : Fault (genK24NLaunch (plan128 v) env σ₀ C N) f' := by
  rcases hf with ⟨a, c, hpc, hns, hm⟩ | ⟨o, ho, hpf⟩
  · left
    have hr := hR.2 a
    rw [hpc] at hr
    obtain ⟨c', hc', hr'⟩ := optionRel_some hr
    refine ⟨a, c', hc', fun ⟨t', st'⟩ => hns ?_, ?_⟩
    · obtain ⟨t, st, -⟩ := k24Wrap_step_rev hR hO st'
      exact ⟨t, st⟩
    · cases c with
      | ready q =>
        cases c' with
        | ready => trivial
        | waiting => exact hr'.elim
      | waiting h t k =>
        cases c' with
        | ready => exact hr'.elim
        | waiting h' t' k' =>
          obtain ⟨rfl, rfl, -⟩ := hr'
          rintro ⟨own, ⟨pre, x, post, mid, vs, e, fg, bm⟩⟩
          refine hm ⟨own, ?_⟩
          rw [hR.1]
          exact ⟨pre, x, post, mid, vs, e, k24Gen_fireGroup fg, bm⟩
  · right
    refine ⟨o, (congrArg Machine.pending hR.1) ▸ ho, ?_⟩
    unfold PendingFault at hpf ⊢
    rw [hR.1, k24Wrap_running hR] at hpf
    exact hpf

/-- CANDIDATE (owner option (d)). **`¬ Fault` for the wrapper** over runs, under the premises of
`genK24P_not_fault`. -/
theorem k24Wrap_not_fault (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (hsym : K24SignalSymm env) {sched : Schedule} {f : Config (K24RPC v env σ₀ C N)}
    (run : Run (k24WrapLaunch v env σ₀ C N) ((k24WrapLaunch v env σ₀ C N).initial σ) sched f) :
    ¬ Fault (k24WrapLaunch v env σ₀ C N) f := by
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim (k24Wrap_initial_rel v env σ₀ C N σ) run
  have hO := k24Wrap_run_own (k24Wrap_initial_own v env σ₀ C N σ) run
  exact fun hf => genK24P_not_fault v env hN hσ hcount hN128 h1 h2 hsym run'
    (k24Wrap_fault_transfer hR hO hf)

/-- CANDIDATE (owner option (d)). **`Completes` for the wrapper**, the converse transfer: the
completing race-free generated run (`genK24P_completes`) is matched by a wrapper run
(`k24Wrap_run_rev_initial`) that is complete and has the same history. -/
theorem k24Wrap_completes (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (hsym : K24SignalSymm env) : Completes (k24WrapLaunch v env σ₀ C N) σ := by
  obtain ⟨sched, f', run', hc, hdr⟩ := genK24P_completes v env hN hσ hcount hN128 h1 h2 hsym
  obtain ⟨f, run, hR⟩ := k24Wrap_run_rev_initial v env σ₀ C N run'
  refine ⟨sched, f, run, k24Wrap_complete_rev hR hc, ?_⟩
  rw [show f.history = f'.history from congrArg Machine.history hR.1]
  exact hdr

end Candidate16

#axiomsClean k24Wrap_next_own
#axiomsClean k24Wrap_initial_own
#axiomsClean k24Wrap_step_own
#axiomsClean k24Wrap_run_own
#axiomsClean k24Wrap_localNext
#axiomsClean k24Wrap_start_isSome
#axiomsClean k24Wrap_pidLength
#axiomsClean k24Wrap_nestedPath
#axiomsClean k24Wrap_uniqueThreadPath
#axiomsClean k24Wrap_rosters
#axiomsClean k24Wrap_drf
#axiomsClean k24Gen_fire
#axiomsClean k24Gen_fireGroup
#axiomsClean optionRel_some_r
#axiomsClean optionRel_none_iff
#axiomsClean k24Wrap_step_rev
#axiomsClean k24Wrap_run_rev
#axiomsClean k24Wrap_run_rev_initial
#axiomsClean k24Wrap_complete_rev
#axiomsClean k24Wrap_running
#axiomsClean k24Wrap_fault_transfer
#axiomsClean k24Wrap_not_fault
#axiomsClean k24Wrap_completes

#print axioms k24Wrap_next_own
#print axioms k24Wrap_initial_own
#print axioms k24Wrap_step_own
#print axioms k24Wrap_run_own
#print axioms k24Wrap_localNext
#print axioms k24Wrap_start_isSome
#print axioms k24Wrap_pidLength
#print axioms k24Wrap_nestedPath
#print axioms k24Wrap_uniqueThreadPath
#print axioms k24Wrap_rosters
#print axioms k24Wrap_drf
#print axioms k24Gen_fire
#print axioms k24Gen_fireGroup
#print axioms optionRel_some_r
#print axioms optionRel_none_iff
#print axioms k24Wrap_step_rev
#print axioms k24Wrap_run_rev
#print axioms k24Wrap_run_rev_initial
#print axioms k24Wrap_complete_rev
#print axioms k24Wrap_running
#print axioms k24Wrap_fault_transfer
#print axioms k24Wrap_not_fault
#print axioms k24Wrap_completes

/-! ## CANDIDATE (round 17, owner option (d)): the wrapper's `SoundLaunch` value

CANDIDATE, PENDING THE OWNER'S CHOICE (owner option (d)), NO CLAIM. It is not a ledger claim, it
changes no signed statement or frozen definition, and it does not change `SoundLaunch`. -/

section Candidate17

/-- CANDIDATE, PENDING THE OWNER'S CHOICE (owner option (d)); NOT A LEDGER CLAIM. **The wrapper's
field theorems assembled into one `SoundLaunch` value**, under the named premises of its fields:
`K24GridRank` (`pidLength`), and `K24Roster` and `K24CounterInit` (`rosters`). Every field
type-checks against the unchanged `SoundLaunch`. -/
theorem k24Wrap_soundLaunch_candidate (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N : Nat} (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hg : K24GridRank env N)
    (hro : K24Roster N (genK24NLaunch (plan128 v) env σ₀ C N))
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N)) :
    SoundLaunch (k24WrapLaunch v env σ₀ C N) where
  localNext := k24Wrap_localNext v env σ₀ C N
  footprints := k24Wrap_footprints v env hN hσ hcount
  pidLength := k24Wrap_pidLength v env σ₀ hg
  groups := k24Wrap_groups v env hN hσ hcount
  nestedPath := k24Wrap_nestedPath v env hN hσ hcount
  uniqueThreadPath := k24Wrap_uniqueThreadPath v env hN hσ hcount
  rosters := k24Wrap_rosters v env hN hσ hcount hro hinit

end Candidate17

/-! ## Round 17: the converse of the fold (UNSIGNED)

Hand runs map onto generated runs. The stuttering map: the `DD:201` group (arrival and wait) and
the patched 218–221 tail are invisible to the hand model, and a hand step stands for a block of
128 thread steps of one rank. -/

/-- UNSIGNED (round 17). A run of a list of agent steps keeps every property that each of those
steps keeps. -/
theorem run_preserve {P : Type} {l : Launch P} (Q : Config P → Prop) (R : Agent → Prop)
    (h : ∀ s t c, R c → step l s (.agent c) t → Q s → Q t) :
    ∀ {s xs u}, Run l s xs u → (∀ x ∈ xs, ∃ c, x = .agent c ∧ R c) → Q s → Q u := by
  intro s xs u run
  induction run with
  | nil => exact fun _ hq => hq
  | cons st _ ih =>
    intro hxs hq
    obtain ⟨c, rfl, hc⟩ := hxs _ List.mem_cons_self
    exact ih (fun x hx => hxs x (List.mem_cons_of_mem _ hx)) (h _ _ _ hc st hq)

/-- UNSIGNED (round 17). **Blocks of agent steps, one agent after another.** If every agent of a
list without repeats can take its own block from its `Pre` state to its `Post` state in every
reachable state, and other agents' steps keep `Pre` and `Post`, then the concatenated blocks run
and end with every agent of the list at `Post`. -/
theorem run_each {P : Type} {l : Launch P} {s0 : Config P} {A : Type} (ag : A → Agent)
    (Pre Post : Config P → A → Prop)
    (hstab : ∀ s t b c, step l s (.agent c) t → c ≠ ag b →
      (Pre s b → Pre t b) ∧ (Post s b → Post t b))
    (hdo : ∀ pre s b, Run l s0 pre s → Pre s b →
      ∃ xs u, Run l s xs u ∧ (∀ x ∈ xs, x = .agent (ag b)) ∧ Post u b) :
    ∀ (L : List A), (L.map ag).Nodup → ∀ pre s, Run l s0 pre s → (∀ b ∈ L, Pre s b) →
      ∃ xs u, Run l s xs u ∧ (∀ x ∈ xs, ∃ b ∈ L, x = .agent (ag b)) ∧ ∀ b ∈ L, Post u b := by
  intro L
  induction L with
  | nil => exact fun _ _ s _ _ => ⟨[], s, .nil _, by simp, by simp⟩
  | cons b L ih =>
    intro hnd pre s run hpre
    simp only [List.map_cons, List.nodup_cons, List.mem_map, not_exists, not_and] at hnd
    obtain ⟨xs, u, ru, hxs, hb⟩ := hdo pre s b run (hpre b List.mem_cons_self)
    have hpreU : ∀ b' ∈ L, Pre u b' := fun b' hb' =>
      run_preserve (fun s => Pre s b') (fun c => c = ag b) (fun s t c hc st hq =>
        (hstab s t b' c st (by rw [hc]; exact fun e => hnd.1 b' hb' e.symm)).1 hq) ru
        (fun x hx => ⟨_, hxs x hx, rfl⟩) (hpre b' (List.mem_cons_of_mem _ hb'))
    obtain ⟨ys, w, rw', hys, hP⟩ := ih hnd.2 (pre ++ xs) u (run_append run ru) hpreU
    refine ⟨xs ++ ys, w, run_append ru rw', fun x hx => ?_, fun b' hb' => ?_⟩
    · rcases List.mem_append.1 hx with hx | hx
      · exact ⟨b, List.mem_cons_self, hxs x hx⟩
      · obtain ⟨b'', hb'', e⟩ := hys x hx
        exact ⟨b'', List.mem_cons_of_mem _ hb'', e⟩
    · rcases List.mem_cons.1 hb' with rfl | hb'
      · refine run_preserve (fun s => Post s b') (fun c => ∃ b'' ∈ L, c = ag b'')
          (fun s t c hc st hq => (hstab s t b' c st ?_).2 hq) rw' (fun x hx => ?_) hb
        · obtain ⟨b'', hb'', rfl⟩ := hc; exact fun e => hnd.1 b'' hb'' e
        · obtain ⟨b'', hb'', e⟩ := hys x hx; exact ⟨_, e, b'', hb'', rfl⟩
      · exact hP b' hb'

section Round17
variable (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}

/-- UNSIGNED (round 17). A segment step of a ready thread whose next group is `h` alone ends
waiting at `h`. -/
theorem genK24P_seg_to (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) {q : Cursor}
    (hpc : f.pc (genAgent r tx) = some (.ready (.ok q))) {h : Emission}
    {P : (List (Option VeriTile.Triton.MemCell) → Except String Cursor) → Prop}
    (hn : ∀ σ', ∃ k, (prog v C N r tx).next (.ok q) σ' = .emitGroup h [] k ∧ P k) :
    ∃ u k, step (genK24NLaunch (plan128 v) env σ₀ C N) f (.agent (genAgent r tx)) u ∧
      u.pc (genAgent r tx) = some (.waiting h [] k) ∧ P k := by
  obtain ⟨u, st⟩ := genK24P_seg_step v env hN hσ hcount run hr htx hpc
  have hprog := genK24P_program (C := C) (plan128 v) env σ₀ hr htx
  obtain ⟨k, hk, hP⟩ := hn f.mem
  refine ⟨u, k, st, ?_, hP⟩
  cases st with
  | segment atPC code owner access success =>
    rw [hpc] at atPC
    cases atPC
    simp only [Function.update_self, hprog]
    rw [hk]; rfl
  | fire atPC => rw [hpc] at atPC; cases atPC

/-- UNSIGNED (round 17). A thread waiting at a single group that can fire takes the fire step;
the group's occurrence enters the history. -/
theorem genK24P_fire_to (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} {h : Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting h [] k))
    (hf : ∃ final vs, FireGroup (genK24NLaunch (plan128 v) env σ₀ C N) (genAgent r tx)
      f.toMachine [h] final vs) :
    ∃ u vs, step (genK24NLaunch (plan128 v) env σ₀ C N) f (.agent (genAgent r tx)) u ∧
      u.pc (genAgent r tx) = some (.ready (k vs)) ∧ Occurrence.issued (genAgent r tx) h ∈ u.history := by
  obtain ⟨final, vs, g⟩ := hf
  have hreach := (run_reach run).1 _ _ hpc
  refine ⟨_, vs, .fire hpc (genK24P_groups_within v env hN hσ hcount hreach) g, by simp, ?_⟩
  show _ ∈ final.history
  rw [fireGroup_history g]; simp

/-- UNSIGNED (round 17). Counter 0 reaches `128 N` once every thread's `DD:201` arrival is in the
history. -/
theorem genK24P_c0_ge (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    (hA : ∀ r tx, r < N → tx < 128 → tokA r tx ∈ f.history) :
    128 * N ≤ Counter.value (genK24NLaunch (plan128 v) env σ₀ C N).initialCount f.trace
      (BlocksCut.counter 0) := by
  have hval := value_cnt (genK24NLaunch (plan128 v) env σ₀ C N).initialCount
  rw [Machine.trace, hval _ _ (genK24P_bump_add v env hN hσ hcount run _)]
  refine le_trans ?_ (Nat.le_add_left _ _)
  have := filter_len_ge (h := f.history) (P := IsCnt (BlocksCut.counter 0))
    (Finset.range N ×ˢ Finset.range 128) (fun p => tokA p.1 p.2) ?_ ?_
  · simpa [Finset.card_product, Nat.mul_comm] using this
  · rintro ⟨r, tx⟩ - ⟨r', tx'⟩ - he
    simp only [tokA, Occurrence.issued.injEq] at he
    obtain ⟨rfl, rfl⟩ := genAgent_inj he.1; rfl
  · rintro ⟨r, tx⟩ hp
    simp only [Finset.mem_product, Finset.mem_range] at hp
    exact ⟨hA r tx hp.1 hp.2, by simp [IsCnt, tokA, eArr, Occurrence.event?, Event.bump?]⟩

/-- UNSIGNED (round 17). **The `DD:201` arrival block of one thread** (three steps): from its
start cursor the thread runs its first segment, fires its arrival and runs to the `DD:201` wait. -/
theorem genK24P_arrive (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hpc : f.pc (genAgent r tx) =
      some (.ready (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])))) :
    ∃ xs u, Run (genK24NLaunch (plan128 v) env σ₀ C N) f xs u ∧
      (∀ x ∈ xs, x = .agent (genAgent r tx)) ∧
      (∃ k, u.pc (genAgent r tx) = some (.waiting (eWait1 N r tx) [] k) ∧ K2 v C N r tx k) ∧
      tokA r tx ∈ u.history := by
  obtain ⟨u1, k1, st1, hp1, hk1⟩ := genK24P_seg_to v env hN hσ hcount run hr htx hpc
    (genK24P_K1 v hr htx hcount σ₀)
  have run1 := run_snoc run st1
  obtain ⟨pend1, -, -⟩ := genK24P_run_inv v env hN hσ hcount run1
  obtain ⟨u2, vs, st2, hp2, hh2⟩ := genK24P_fire_to v env hN hσ hcount run1 hp1
    (single_bump_fires rfl rfl (fun p h => by cases h) pend1)
  obtain ⟨q, hq, -, hQ1⟩ := hk1 vs
  rw [hq] at hp2
  obtain ⟨u3, k2, st3, hp3, hk2⟩ :=
    genK24P_seg_to v env hN hσ hcount (run_snoc run1 st2) hr htx hp2 hQ1
  exact ⟨_, u3, .cons st1 (.cons st2 (.cons st3 (.nil _))), by simp, ⟨k2, hp3, hk2⟩,
    step_history st3 _ hh2⟩

/-- UNSIGNED (round 17). **The `DD:201` wait of one thread fires** once every thread's arrival is
in the history; the thread is then ready at its clearing cursor (`Q2`). -/
theorem genK24P_wait1 (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting (eWait1 N r tx) [] k)) (hk : K2 v C N r tx k)
    (hA : ∀ r' tx', r' < N → tx' < 128 → tokA r' tx' ∈ f.history) :
    ∃ u, step (genK24NLaunch (plan128 v) env σ₀ C N) f (.agent (genAgent r tx)) u ∧
      ∃ q, u.pc (genAgent r tx) = some (.ready (.ok q)) ∧ Q2 v C N r tx q := by
  obtain ⟨hpend, -, -⟩ := genK24P_run_inv v env hN hσ hcount run
  have hc0 : ∀ p, BlocksCut.counter 0 ≠ .word p := by intro p h; cases h
  have hge := genK24P_c0_ge v env hN hσ hcount run hA
  rcases single_wait (l := genK24NLaunch (plan128 v) env σ₀ C N) (a := genAgent r tx)
      (s := f.toMachine) (x := eWait1 N r tx) rfl rfl hc0 hpend with hf | hb
  · obtain ⟨u, vs, st, hp, -⟩ := genK24P_fire_to v env hN hσ hcount run hpc hf
    obtain ⟨q, hq, -, h2⟩ := hk vs
    exact ⟨u, st, q, by rw [hp, hq], h2⟩
  · exact absurd hge (blocked_singleton hb hpend rfl hc0)

/-- UNSIGNED (round 17). **From the clearing cursor to the release arrival** (one to three steps):
the clearing segment; for `tx < N` the word release fires and the next segment runs. The thread
then waits at its `DD:208` release arrival. -/
theorem genK24P_to_rel (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hN128 : N ≤ 128) {σ : DistState} (h1 : K24WordInitCounting N σ) (hsym : K24SignalSymm env)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) {q : Cursor}
    (hpc : f.pc (genAgent r tx) = some (.ready (.ok q))) (hQ : Q2 v C N r tx q) :
    ∃ xs u, Run (genK24NLaunch (plan128 v) env σ₀ C N) f xs u ∧
      (∀ x ∈ xs, x = .agent (genAgent r tx)) ∧
      ∃ k, u.pc (genAgent r tx) = some (.waiting (eRel r tx) [] k) ∧ K2' v C N r tx k := by
  by_cases hlt : tx < N
  · obtain ⟨u1, k1, st1, hp1, hk1⟩ := genK24P_seg_to v env hN hσ hcount run hr htx hpc
      (fun σ' => (q2_next hQ σ').1 hlt)
    have run1 := run_snoc run st1
    obtain ⟨pend1, -, -⟩ := genK24P_run_inv v env hN hσ hcount run1
    obtain ⟨u2, vs, st2, hp2, -⟩ := genK24P_fire_to v env hN hσ hcount run1 hp1
      (xrel_fires pend1 (genK24P_noInit v env hN hσ hcount run1) hsym
        (genK24P_word_nat v env hN hσ hcount hN128 h1 run1 hr hlt))
    obtain ⟨p, hp, -, hQA⟩ := hk1 vs
    rw [hp] at hp2
    obtain ⟨u3, k3, st3, hp3, hk3⟩ :=
      genK24P_seg_to v env hN hσ hcount (run_snoc run1 st2) hr htx hp2 hQA
    exact ⟨_, u3, .cons st1 (.cons st2 (.cons st3 (.nil _))), by simp, k3, hp3, hk3⟩
  · obtain ⟨u1, k1, st1, hp1, hk1⟩ := genK24P_seg_to v env hN hσ hcount run hr htx hpc
      (fun σ' => (q2_next hQ σ').2 (Nat.le_of_not_lt hlt))
    exact ⟨_, u1, .cons st1 (.nil _), by simp, k1, hp1, hk1⟩

/-- UNSIGNED (round 17). **The release arrival of one thread fires** (the thread's step in the
block of the hand `.barrierArrive` step). -/
theorem genK24P_rel (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting (eRel r tx) [] k)) :
    ∃ u, step (genK24NLaunch (plan128 v) env σ₀ C N) f (.agent (genAgent r tx)) u ∧
      u.pc (genAgent r tx) ≠ none ∧ tokR r tx ∈ u.history := by
  obtain ⟨hpend, -, -⟩ := genK24P_run_inv v env hN hσ hcount run
  obtain ⟨u, vs, st, hp, hh⟩ := genK24P_fire_to v env hN hσ hcount run hpc (rel_fires hpend)
  exact ⟨u, st, by simp [hp], hh⟩

end Round17

/-- UNSIGNED (round 17). No post-release stage waits at the `DD:201` wait (`0 < N`). -/
theorem stPost_not_wait1 {v C N r tx : Nat} (hN : 0 < N)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor} :
    ¬ StPost v C N r tx (.waiting (eWait1 N r tx) [] k) := by
  intro h
  generalize hc : (VeriTile.Dist.Cursor.waiting (eWait1 N r tx) [] k :
    VeriTile.Dist.Cursor (Except String Cursor)) = c at h
  cases h <;> simp_all [eWait1, eWait2, eLd, eSync, SyncCut.half]
  omega

/-- UNSIGNED (round 17). No post-release stage waits at the release arrival. -/
theorem stPost_not_rel {v C N r tx : Nat}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor} :
    ¬ StPost v C N r tx (.waiting (eRel r tx) [] k) := by
  intro h
  generalize hc : (VeriTile.Dist.Cursor.waiting (eRel r tx) [] k :
    VeriTile.Dist.Cursor (Except String Cursor)) = c at h
  cases h <;> simp_all [eRel, eWait2, eLd, eSync, SyncCut.half]

/-- UNSIGNED (round 17). A thread whose pc is `c` with no post-release stage at `c` has not fired
its release arrival. -/
theorem genK24P_no_tokR (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (hpc : f.pc (genAgent r tx) = some c) (hc : ¬ StPost v C N r tx c) : tokR r tx ∉ f.history :=
  fun h => hc ((((genK24P_run_inv v env hN hσ hcount run).2.2 r tx hr htx).2.2.1 h).1 c hpc)

theorem img_wait1 {N : Nat} {s : Config (Except String Cursor)} {r tx : Nat}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : s.pc (genAgent r tx) = some (.waiting (eWait1 N r tx) [] k)) (hR : tokR r tx ∉ s.history) :
    chainPos (handImg N s r tx) = 0 := by
  unfold handImg handPC
  simp [hpc, hR, eWait1, eRel, chainPos]

theorem img_rel {N : Nat} {s : Config (Except String Cursor)} {r tx : Nat}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : s.pc (genAgent r tx) = some (.waiting (eRel r tx) [] k)) :
    1 ≤ chainPos (handImg N s r tx) ∧ (tokR r tx ∉ s.history → chainPos (handImg N s r tx) = 1) := by
  unfold handImg handPC
  by_cases hR : tokR r tx ∈ s.history <;> simp [hpc, hR, chainPos]

theorem img_live {N : Nat} {s : Config (Except String Cursor)} {r tx : Nat}
    (hpc : s.pc (genAgent r tx) ≠ none) : chainPos (handImg N s r tx) ≤ 2 := by
  unfold handImg handPC
  split_ifs <;> simp_all [chainPos]

/-- UNSIGNED (round 17). **The converse of the fold, for chain positions `≤ 2`** (under piece 1,
`K24SignalSymm` and `N ≤ 128`, which the word release needs). For every assignment `T` of chain
positions `≤ 2` to the ranks there is a run of the generated launch whose fold has rank `r` at
`T r`. The run is built from blocks: the `DD:201` arrivals of all `128 N` threads (invisible to the
hand model), the `DD:201` waits, clearing segments and word releases of the threads of every rank
with `T r ≥ 1` (the block of the hand `.zeroCtrl` edges), and the release arrivals of the threads
of every rank with `T r = 2` (the block of the hand `.barrierArrive` step). -/
theorem genK24P_unfold (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (hsym : K24SignalSymm env)
    (T : Nat → Nat) (hT : ∀ r, r < N → T r ≤ 2) :
    ∃ sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
        ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f ∧
      ∀ r, r < N → rankPos N f r = T r := by
  classical
  let ag : Nat × Nat → Agent := fun p => genAgent p.1 p.2
  have hinj : Function.Injective ag := fun p p' e =>
    Prod.ext (genAgent_inj e).1 (genAgent_inj e).2
  let L1 := List.range N ×ˢ List.range 128
  have hall : L1.Nodup := List.nodup_range.product List.nodup_range
  let L2 := L1.filter fun p => decide (1 ≤ T p.1)
  let L4 := L1.filter fun p => decide (2 ≤ T p.1)
  have hm1 : ∀ p, p ∈ L1 ↔ p.1 < N ∧ p.2 < 128 := by
    rintro ⟨a, b⟩; simp [L1, List.mem_product]
  have hm2 : ∀ p, p ∈ L2 ↔ (p.1 < N ∧ p.2 < 128) ∧ 1 ≤ T p.1 := by
    intro p; simp only [L2, List.mem_filter, hm1, decide_eq_true_eq]
  have hm4 : ∀ p, p ∈ L4 ↔ (p.1 < N ∧ p.2 < 128) ∧ 2 ≤ T p.1 := by
    intro p; simp only [L4, List.mem_filter, hm1, decide_eq_true_eq]
  have pcst : ∀ {s t : Config (Except String Cursor)} {c : Agent} (p : Nat × Nat),
      step (genK24NLaunch (plan128 v) env σ₀ C N) s (.agent c) t → c ≠ ag p →
        t.pc (ag p) = s.pc (ag p) := fun p st h => step_pc_other st (Ne.symm h)
  have frame : ∀ (M : List (Nat × Nat)) {s : Config (Except String Cursor)} {xs : Schedule}
      {u : Config (Except String Cursor)}, Run (genK24NLaunch (plan128 v) env σ₀ C N) s xs u →
      (∀ x ∈ xs, ∃ b ∈ M, x = .agent (ag b)) → ∀ p, p ∉ M → u.pc (ag p) = s.pc (ag p) := by
    intro M s xs u ru hx p hp
    exact run_preserve (fun w => w.pc (ag p) = s.pc (ag p)) (fun c => ∃ b ∈ M, c = ag b)
      (fun w t c ⟨b, hb, e⟩ st hq =>
        (pcst p st (by rw [e]; exact fun h => hp (hinj h ▸ hb))).trans hq) ru
      (fun x hx' => by obtain ⟨b, hb, e⟩ := hx x hx'; exact ⟨_, e, b, hb, rfl⟩) rfl
  -- block 1: the `DD:201` arrivals of all threads
  obtain ⟨xs1, u1, ru1, -, hP1⟩ := run_each (s0 := (genK24NLaunch (plan128 v) env σ₀ C N).initial σ) ag
    (fun s p => p.1 < N ∧ p.2 < 128 ∧ s.pc (ag p) =
      some (.ready (.ok (Cursor.start (frame0 C N p.1 σ₀) (genBodyLP N p.2) []))))
    (fun s p => (∃ k, s.pc (ag p) = some (.waiting (eWait1 N p.1 p.2) [] k) ∧ K2 v C N p.1 p.2 k) ∧
      tokA p.1 p.2 ∈ s.history)
    (fun s t p c st hc => ⟨fun ⟨a, b, h⟩ => ⟨a, b, (pcst p st hc).trans h⟩,
      fun ⟨⟨k, h, hk⟩, hh⟩ => ⟨⟨k, (pcst p st hc).trans h, hk⟩, step_history st _ hh⟩⟩)
    (fun pre s p run ⟨hr, htx, hpc⟩ => genK24P_arrive v env hN hσ hcount run hr htx hpc)
    L1 (List.Nodup.map hinj hall) [] _ (.nil _) (fun p hp => by
      obtain ⟨hr, htx⟩ := (hm1 p).1 hp
      refine ⟨hr, htx, ?_⟩
      simp [Launch.initial, ag, (genK24P_thread_run_fill (C := C) v env hr hN htx hσ hcount).1])
  have hA1 : ∀ r tx, r < N → tx < 128 → tokA r tx ∈ u1.history :=
    fun r tx hr htx => (hP1 (r, tx) ((hm1 _).2 ⟨hr, htx⟩)).2
  -- block 2: the `DD:201` waits of the threads of the ranks with `T r ≥ 1`
  obtain ⟨xs2, u2, ru2, hx2, hP2⟩ := run_each (s0 := (genK24NLaunch (plan128 v) env σ₀ C N).initial σ) ag
    (fun s p => (∃ k, s.pc (ag p) = some (.waiting (eWait1 N p.1 p.2) [] k) ∧ K2 v C N p.1 p.2 k) ∧
      ∀ r tx, r < N → tx < 128 → tokA r tx ∈ s.history)
    (fun s p => ∃ q, s.pc (ag p) = some (.ready (.ok q)) ∧ Q2 v C N p.1 p.2 q)
    (fun s t p c st hc => ⟨fun ⟨⟨k, h, hk⟩, hh⟩ => ⟨⟨k, (pcst p st hc).trans h, hk⟩,
        fun r tx hr htx => step_history st _ (hh r tx hr htx)⟩,
      fun ⟨q, h, hq⟩ => ⟨q, (pcst p st hc).trans h, hq⟩⟩)
    (fun pre s p run ⟨⟨k, hpc, hk⟩, hA⟩ => by
      obtain ⟨u, st, q, hq, hQ⟩ := genK24P_wait1 v env hN hσ hcount run hpc hk hA
      exact ⟨[.agent (ag p)], u, .cons st (.nil _), by simp, q, hq, hQ⟩)
    L2 (List.Nodup.map hinj (hall.filter _)) xs1 u1 ru1
    (fun p hp => ⟨(hP1 p (List.mem_of_mem_filter hp)).1, hA1⟩)
  -- block 3: the clearing segments and word releases of the same threads
  obtain ⟨xs3, u3, ru3, hx3, hP3⟩ := run_each (s0 := (genK24NLaunch (plan128 v) env σ₀ C N).initial σ) ag
    (fun s p => p.1 < N ∧ p.2 < 128 ∧ ∃ q, s.pc (ag p) = some (.ready (.ok q)) ∧ Q2 v C N p.1 p.2 q)
    (fun s p => ∃ k, s.pc (ag p) = some (.waiting (eRel p.1 p.2) [] k))
    (fun s t p c st hc => ⟨fun ⟨a, b, q, h, hq⟩ => ⟨a, b, q, (pcst p st hc).trans h, hq⟩,
      fun ⟨k, h⟩ => ⟨k, (pcst p st hc).trans h⟩⟩)
    (fun pre s p run ⟨hr, htx, q, hq, hQ⟩ => by
      obtain ⟨xs, u, ru, hxs, k, hk, -⟩ :=
        genK24P_to_rel v env hN hσ hcount hN128 h1 hsym run hr htx hq hQ
      exact ⟨xs, u, ru, hxs, k, hk⟩)
    L2 (List.Nodup.map hinj (hall.filter _)) (xs1 ++ xs2) u2 (run_append ru1 ru2)
    (fun p hp => ⟨((hm2 p).1 hp).1.1, ((hm2 p).1 hp).1.2, hP2 p hp⟩)
  -- block 4: the release arrivals of the threads of the ranks with `T r = 2`
  obtain ⟨xs4, u4, ru4, hx4, hP4⟩ := run_each (s0 := (genK24NLaunch (plan128 v) env σ₀ C N).initial σ) ag
    (fun s p => ∃ k, s.pc (ag p) = some (.waiting (eRel p.1 p.2) [] k))
    (fun s p => s.pc (ag p) ≠ none ∧ tokR p.1 p.2 ∈ s.history)
    (fun s t p c st hc => ⟨fun ⟨k, h⟩ => ⟨k, (pcst p st hc).trans h⟩,
      fun ⟨h, hh⟩ => ⟨by rw [pcst p st hc]; exact h, step_history st _ hh⟩⟩)
    (fun pre s p run ⟨k, hpc⟩ => by
      obtain ⟨u, st, hn, hR⟩ := genK24P_rel v env hN hσ hcount run hpc
      exact ⟨[.agent (ag p)], u, .cons st (.nil _), by simp, hn, hR⟩)
    L4 (List.Nodup.map hinj (hall.filter _)) (xs1 ++ xs2 ++ xs3) u3
    (run_append (run_append ru1 ru2) ru3)
    (fun p hp => hP3 p ((hm2 p).2 ⟨((hm4 p).1 hp).1, by have := ((hm4 p).1 hp).2; omega⟩))
  have run := run_append (run_append (run_append ru1 ru2) ru3) ru4
  have h24 : ∀ x ∈ xs4, ∃ b ∈ L2, x = .agent (ag b) := fun x hx => by
    obtain ⟨b, hb, e⟩ := hx4 x hx
    exact ⟨b, (hm2 b).2 ⟨((hm4 b).1 hb).1, by have := ((hm4 b).1 hb).2; omega⟩, e⟩
  refine ⟨_, u4, run, fun r hr => ?_⟩
  have hN0 : 0 < N := by omega
  have hTr := hT r hr
  rcases (show T r = 0 ∨ T r = 1 ∨ T r = 2 by omega) with h0 | h0 | h0
  · -- `T r = 0`: thread 0 of rank `r` still waits at its `DD:201` wait
    have hp : (r, 0) ∉ L2 := fun h => by have := ((hm2 _).1 h).2; simp at this; omega
    have hpc : u4.pc (ag (r, 0)) = u1.pc (ag (r, 0)) :=
      frame L2 (run_append (run_append ru2 ru3) ru4) (fun x hx => by
        rcases List.mem_append.1 hx with hx | hx
        · rcases List.mem_append.1 hx with hx | hx
          · exact hx2 x hx
          · exact hx3 x hx
        · exact h24 x hx) _ hp
    obtain ⟨⟨k, hk, -⟩, -⟩ := hP1 (r, 0) ((hm1 _).2 ⟨hr, by simp⟩)
    rw [hk] at hpc
    have hR := genK24P_no_tokR v env hN hσ hcount run hr (by simp) hpc (stPost_not_wait1 hN0)
    have := rankPos_le N u4 r (tx := 0) (by simp)
    rw [img_wait1 hpc hR] at this
    omega
  · -- `T r = 1`: every thread of rank `r` waits at its release arrival
    have hat : ∀ tx, tx < 128 → ∃ k, u4.pc (genAgent r tx) = some (.waiting (eRel r tx) [] k) := by
      intro tx htx
      have hp : (r, tx) ∉ L4 := fun h => by have := ((hm4 _).1 h).2; simp at this; omega
      have hpc : u4.pc (ag (r, tx)) = u3.pc (ag (r, tx)) := frame L4 ru4 hx4 _ hp
      obtain ⟨k, hk⟩ := hP3 (r, tx) ((hm2 _).2 ⟨⟨hr, htx⟩, by simp; omega⟩)
      exact ⟨k, hpc.trans hk⟩
    obtain ⟨k0, hk0⟩ := hat 0 (by simp)
    have hR := genK24P_no_tokR v env hN hσ hcount run hr (by simp) hk0 stPost_not_rel
    have hup := rankPos_le N u4 r (tx := 0) (by simp)
    rw [(img_rel hk0).2 hR] at hup
    have hlo : 1 ≤ rankPos N u4 r := le_rankPos fun tx htx => by
      obtain ⟨k, hk⟩ := hat tx htx; exact (img_rel hk).1
    omega
  · -- `T r = 2`: every thread of rank `r` has fired its release arrival and is live
    have hat : ∀ tx, tx < 128 → u4.pc (genAgent r tx) ≠ none ∧ tokR r tx ∈ u4.history :=
      fun tx htx => hP4 (r, tx) ((hm4 _).2 ⟨⟨hr, htx⟩, by simp; omega⟩)
    have hup := (rankPos_le N u4 r (tx := 0) (by simp)).trans (img_live (hat 0 (by simp)).1)
    have hlo : 2 ≤ rankPos N u4 r := le_rankPos fun tx htx => img_ge2 (hat tx htx).2
    omega

/-- UNSIGNED (round 17). **The fold and its converse, for chain positions `≤ 2`.** For every
assignment `T` of chain positions `≤ 2` to the ranks, the hand model `repairedK24Launch`
reaches the state with rank agent `r` ready at `posPC (T r)` (`hand_targets`), and the generated
launch has a run whose fold is `T` (`genK24P_unfold`); by `genK24P_fold` every generated run folds
to such a hand state. -/
theorem genK24P_fold_converse (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (hsym : K24SignalSymm env)
    {vv : NotifyVariant} (hvv : vv.symmetric = Bool.true) (σ' : DistState)
    (T : Fin N → Nat) (hT : ∀ r, T r ≤ 2) :
    (∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ') xs g ∧
      ∀ r, g.pc (notifyAgent r) = some (.ready (posPC (T r)))) ∧
    ∃ sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
        ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f ∧
      ∀ r : Fin N, rankPos N f r.val = T r := by
  refine ⟨hand_targets hvv σ' T (fun r h => absurd h (by have := hT r; omega)), ?_⟩
  obtain ⟨sched, f, run, hf⟩ := genK24P_unfold v env hN hσ hcount hN128 h1 hsym
    (fun r => if h : r < N then T ⟨r, h⟩ else 0)
    (fun r hr => by simp only [hr, dite_true]; exact hT _)
  exact ⟨sched, f, run, fun r => by simpa [r.isLt] using hf r.val r.isLt⟩

/-! ## Round 17: the postcondition for every `0 < C` (UNSIGNED)

For `1 < C` the generated clears also zero cells that are no hand control word
(`genK24P_extra_cell`), so the hand frame holds only outside every thread's cleared share. -/

/-- No thread clears a cell outside the four control tensors. -/
theorem not_clearedBy_region {v C N : Nat} {p : Addr}
    (hp : ∀ region ∈ ctrlRegions, p.region ≠ ⟨region⟩) :
    ∀ r tx, r < N → tx < 128 → ¬ ClearedBy v C N r tx p := fun _ _ _ _ h => by
  obtain ⟨region, hreg, -, he, -⟩ := clearedBy_addr h
  exact hp region hreg he

/-- UNSIGNED (round 17). **The postcondition of the generated launch for every `0 < C`.** Every
complete run of the generated launch from `σ` ends with every hand channel control word
`ctrlAddr s d slot` at the generated zero `zeroCell`, every cell of every thread's cleared share
(for `1 < C` this includes cells that are no hand control word) at `zeroCell`, every cell `p`
that is in no thread's cleared share (`¬ ClearedBy v C N r tx p` for every `r < N`, `tx < 128`),
is not in the region `barrier_signal` (on any rank) and is in no thread-local space
`.local ⟨r, [0]⟩ tx` at its value in `σ`, and so the three frame clauses of
`AfterNotifyCachedDispatchFrame`. -/
theorem genK24P_post (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hC : 0 < C)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) (hc : Complete f) :
    (∀ s d : Fin N, ∀ slot : Fin 4,
      f.mem.cell (ctrlAddr s.val d.val slot) = zeroCell C N d.val "channel_start_offset") ∧
    (∀ r tx p, r < N → tx < 128 → ClearedBy v C N r tx p →
      f.mem.cell p = zeroCell C N r "channel_start_offset") ∧
    (∀ p, (∀ r tx, r < N → tx < 128 → ¬ ClearedBy v C N r tx p) →
      p.region ≠ ⟨"barrier_signal"⟩ → (∀ r tx, p.space ≠ .local ⟨r, [0]⟩ tx) →
      f.mem.cell p = σ.cell p) ∧
    (∀ s d : Fin N, f.mem.cell (rankPrefixAddr s.val d.val) = σ.cell (rankPrefixAddr s.val d.val)) ∧
    (∀ d : Fin N, ∀ row j : Nat,
      f.mem.cell (recvTopkIdxAddr d.val row j) = σ.cell (recvTopkIdxAddr d.val row j)) ∧
    (∀ d : Fin N, ∀ row j : Nat,
      f.mem.cell (recvTopkWeightAddr d.val row j) = σ.cell (recvTopkWeightAddr d.val row j)) := by
  have hI := genK24P_run_ctrl v env hN hσ hcount run
  have hcl : ∀ r tx p, r < N → tx < 128 → ClearedBy v C N r tx p →
      f.mem.cell p = zeroCell C N r "channel_start_offset" :=
    fun r tx p hr htx h => hI.1 r tx hr htx (.inr (.inr (hc.1 _))) p h
  have frame : ∀ p, (∀ r tx, r < N → tx < 128 → ¬ ClearedBy v C N r tx p) →
      p.region ≠ ⟨"barrier_signal"⟩ → (∀ r tx, p.space ≠ .local ⟨r, [0]⟩ tx) →
      f.mem.cell p = σ.cell p := by
    intro p hp hw hl
    refine hI.2 p (fun r tx hr htx ho => ?_) hw
    rcases ho with ho | ho
    · exact hp r tx hr htx ho
    · exact hl r tx ho
  refine ⟨fun s d slot => ?_, hcl, frame, fun s d => ?_, fun d row j => ?_, fun d row j => ?_⟩
  · exact hcl d.val _ _ d.isLt (Nat.mod_lt _ (by decide))
      ⟨slotRegion slot, by fin_cases slot <;> simp [slotRegion, ctrlRegions],
        genK24P_hand_store_owner hC s.isLt slot⟩
  · exact frame _ (not_clearedBy_region (by simp [ctrlRegions, rankPrefixAddr]))
      (by simp [rankPrefixAddr]) (by simp [rankPrefixAddr])
  · exact frame _ (not_clearedBy_region (by simp [ctrlRegions, recvTopkIdxAddr]))
      (by simp [recvTopkIdxAddr]) (by simp [recvTopkIdxAddr])
  · exact frame _ (not_clearedBy_region (by simp [ctrlRegions, recvTopkWeightAddr]))
      (by simp [recvTopkWeightAddr]) (by simp [recvTopkWeightAddr])

/-- UNSIGNED (round 17). **The postcondition transfer for every `0 < C`.** For every complete run
`f` of the generated launch and every complete run `g` of `repairedK24Launch` from the same `σ`:
`g` meets the unsigned hand postcondition `AfterNotifyCachedDispatchFrame`; the two final memories
agree on every cell `p` that is no hand control word (`¬ IsChannelCtrlAddr N p`), is in no
thread's cleared share (`¬ ClearedBy v C N r tx p` for every `r < N`, `tx < 128`), is not in the
region `barrier_signal` (on any rank) and is in no thread-local space `.local ⟨r, [0]⟩ tx`; on each
hand control word the hand zero `.of .nat 0`
is the generated `zeroCell`; and on a cleared cell that is no hand control word (an extra cell,
`1 < C`) the generated memory holds `zeroCell` while the hand memory keeps the value in `σ`. -/
theorem genK24P_post_transfer (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hC : 0 < C)
    {σ : DistState} (hnum : σ.numRanks = N) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) (hc : Complete f)
    {xs : Schedule} {g : Config K24PC}
    (hrun : Run (repairedK24Launch N repairedNotifyVariant)
      ((repairedK24Launch N repairedNotifyVariant).initial σ) xs g) (hg : Complete g) :
    AfterNotifyCachedDispatchFrame N σ g.mem ∧
    (∀ p, ¬ IsChannelCtrlAddr N p → (∀ r tx, r < N → tx < 128 → ¬ ClearedBy v C N r tx p) →
      p.region ≠ ⟨"barrier_signal"⟩ → (∀ r tx, p.space ≠ .local ⟨r, [0]⟩ tx) →
      f.mem.cell p = g.mem.cell p) ∧
    (∀ s d : Fin N, ∀ slot : Fin 4, g.mem.cell (ctrlAddr s.val d.val slot) = .of .nat 0 ∧
      f.mem.cell (ctrlAddr s.val d.val slot) = zeroCell C N d.val "channel_start_offset") ∧
    ∀ r tx p, r < N → tx < 128 → ClearedBy v C N r tx p → ¬ IsChannelCtrlAddr N p →
      f.mem.cell p = zeroCell C N r "channel_start_offset" ∧ g.mem.cell p = σ.cell p := by
  have hpost := (repairedK24_implementsAll_frame N σ hnum).2 xs g hrun hg
  have hgen := genK24P_post v env hN hσ hcount hC run hc
  refine ⟨hpost, fun p hp hcl hw hl => (hgen.2.2.1 p hcl hw hl).trans
      (repairedK24_frame N σ hrun hp).symm, fun s d slot => ⟨?_, hgen.1 s d slot⟩,
    fun r tx p hr htx h hp => ⟨hgen.2.1 r tx p hr htx h, repairedK24_frame N σ hrun hp⟩⟩
  obtain ⟨h0, h1, h2, h3⟩ := hpost.2.1 s d
  fin_cases slot
  exacts [h0, h1, h2, h3]

#axiomsClean k24Wrap_soundLaunch_candidate
#axiomsClean run_preserve
#axiomsClean run_each
#axiomsClean genK24P_seg_to
#axiomsClean genK24P_fire_to
#axiomsClean genK24P_c0_ge
#axiomsClean genK24P_arrive
#axiomsClean genK24P_wait1
#axiomsClean genK24P_to_rel
#axiomsClean genK24P_rel
#axiomsClean stPost_not_wait1
#axiomsClean stPost_not_rel
#axiomsClean genK24P_no_tokR
#axiomsClean img_wait1
#axiomsClean img_rel
#axiomsClean img_live
#axiomsClean genK24P_unfold
#axiomsClean genK24P_fold_converse
#axiomsClean not_clearedBy_region
#axiomsClean genK24P_post
#axiomsClean genK24P_post_transfer

#print axioms k24Wrap_soundLaunch_candidate
#print axioms run_preserve
#print axioms run_each
#print axioms genK24P_seg_to
#print axioms genK24P_fire_to
#print axioms genK24P_c0_ge
#print axioms genK24P_arrive
#print axioms genK24P_wait1
#print axioms genK24P_to_rel
#print axioms genK24P_rel
#print axioms stPost_not_wait1
#print axioms stPost_not_rel
#print axioms genK24P_no_tokR
#print axioms img_wait1
#print axioms img_rel
#print axioms img_live
#print axioms genK24P_unfold
#print axioms genK24P_fold_converse
#print axioms not_clearedBy_region
#print axioms genK24P_post
#print axioms genK24P_post_transfer

/-! ## Round 18: the rank-local finish block (UNSIGNED)

After its release arrival a thread runs the `DD:208` return (the wait on counter 0 at `2 (128 N)`),
the patched-220 load (`tx < N`) and patched 221 (the arrival and the return on the 128-thread
barrier of its CTA), and finishes. The return of patched 221 needs the arrivals of all 128 threads
of the same rank, so the block is run in two passes over the threads of the ranks it finishes. -/

/-- UNSIGNED (round 18). A run keeps every occurrence of the history. -/
theorem run_hist {P : Type} {l : Launch P} {s u : Config P} {xs : Schedule} (r : Run l s xs u) :
    ∀ o ∈ s.history, o ∈ u.history := by
  induction r with
  | nil => exact fun o h => h
  | cons st _ ih => exact fun o h => ih o (step_history st o h)

section Round18
variable (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}

/-- UNSIGNED (round 18). Counter 0 reaches `2 (128 N)` once every thread's `DD:201` arrival and
`DD:208` release arrival are in the history. -/
theorem genK24P_c0_ge2 (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    (hAR : ∀ r tx, r < N → tx < 128 → tokA r tx ∈ f.history ∧ tokR r tx ∈ f.history) :
    2 * (128 * N) ≤ Counter.value (genK24NLaunch (plan128 v) env σ₀ C N).initialCount f.trace
      (BlocksCut.counter 0) := by
  have hval := value_cnt (genK24NLaunch (plan128 v) env σ₀ C N).initialCount
  rw [Machine.trace, hval _ _ (genK24P_bump_add v env hN hσ hcount run _)]
  refine le_trans ?_ (Nat.le_add_left _ _)
  have := filter_len_ge (h := f.history) (P := IsCnt (BlocksCut.counter 0))
    (Finset.range N ×ˢ Finset.range 256)
    (fun p => if p.2 < 128 then tokA p.1 p.2 else tokR p.1 (p.2 - 128)) ?_ ?_
  · simp only [Finset.card_product, Finset.card_range] at this; omega
  · rintro ⟨r, j⟩ hj ⟨r', j'⟩ hj' he
    simp only [Finset.coe_product, Set.mem_prod, Finset.coe_range, Set.mem_Iio] at hj hj'
    simp only at he
    split_ifs at he with ha hb hb
    · simp only [tokA, Occurrence.issued.injEq] at he
      obtain ⟨rfl, rfl⟩ := genAgent_inj he.1; rfl
    · simp [tokA, tokR, eArr, eRel] at he
    · simp [tokA, tokR, eArr, eRel] at he
    · simp only [tokR, Occurrence.issued.injEq] at he
      obtain ⟨rfl, h⟩ := genAgent_inj he.1
      simp only [Prod.mk.injEq, true_and]; omega
  · rintro ⟨r, j⟩ hp
    simp only [Finset.mem_product, Finset.mem_range] at hp
    simp only
    split_ifs with hj
    · exact ⟨(hAR r j hp.1 hj).1, by simp [IsCnt, tokA, eArr, Occurrence.event?, Event.bump?]⟩
    · exact ⟨(hAR r (j - 128) hp.1 (by omega)).2,
        by simp [IsCnt, tokR, eRel, Occurrence.event?, Event.bump?]⟩

/-- UNSIGNED (round 18). The phase counter of rank `r`'s 128-thread barrier reaches 128 once the
patched-221 arrivals of all 128 threads of rank `r` are in the history. -/
theorem genK24P_phase_ge (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r : Nat} (hS : ∀ tx, tx < 128 → tokS r tx ∈ f.history) :
    128 ≤ Counter.value (genK24NLaunch (plan128 v) env σ₀ C N).initialCount f.trace
      (SyncCut.phaseObject ⟨r, [0]⟩ 128) := by
  have hval := value_cnt (genK24NLaunch (plan128 v) env σ₀ C N).initialCount
  rw [Machine.trace, hval _ _ (genK24P_bump_add v env hN hσ hcount run _)]
  refine le_trans ?_ (Nat.le_add_left _ _)
  have := filter_len_ge (h := f.history) (P := IsCnt (SyncCut.phaseObject ⟨r, [0]⟩ 128))
    (Finset.range 128) (fun tx => tokS r tx) ?_ ?_
  · simpa using this
  · rintro tx - tx' - he
    simp only [tokS, Occurrence.issued.injEq] at he
    exact (genAgent_inj he.1).2
  · intro tx htx
    simp only [Finset.mem_range] at htx
    exact ⟨hS tx htx, by simp [IsCnt, tokS, eSync, SyncCut.half, Occurrence.event?, Event.bump?]⟩

/-- UNSIGNED (round 18). The release arrival fires and the thread is ready at its `DD:208` return
cursor (`Q3`). -/
theorem genK24P_rel_q3 (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting (eRel r tx) [] k)) (hk : K2' v C N r tx k) :
    ∃ u, step (genK24NLaunch (plan128 v) env σ₀ C N) f (.agent (genAgent r tx)) u ∧
      (∃ q, u.pc (genAgent r tx) = some (.ready (.ok q)) ∧ Q3 v C N r tx q) ∧
      tokR r tx ∈ u.history := by
  obtain ⟨hpend, -, -⟩ := genK24P_run_inv v env hN hσ hcount run
  obtain ⟨u, vs, st, hp, hh⟩ := genK24P_fire_to v env hN hσ hcount run hpc (rel_fires hpend)
  obtain ⟨q, hq, -, hQ⟩ := hk vs
  exact ⟨u, st, ⟨q, by rw [hp, hq], hQ⟩, hh⟩

/-- UNSIGNED (round 18). **The patched-221 arrival** (two steps): the arrival on the 128-thread
barrier fires and the next segment runs; the thread then waits at the patched-221 return. -/
theorem genK24P_fin_sync (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting (eSync r tx (2 * 0)) [] k))
    (hk : SyncRest (plan128 v) C N r tx 0 k) :
    ∃ xs u, Run (genK24NLaunch (plan128 v) env σ₀ C N) f xs u ∧
      (∀ x ∈ xs, x = .agent (genAgent r tx)) ∧
      (∃ k', u.pc (genAgent r tx) = some (.waiting (eSync r tx (2 * 0 + 1)) [] k') ∧
        SR2 v C N r tx k') ∧
      tokS r tx ∈ u.history := by
  obtain ⟨hpend, -, -⟩ := genK24P_run_inv v env hN hσ hcount run
  have hph : ∀ p, SyncCut.phaseObject ⟨r, [0]⟩ 128 ≠ .word p := by
    intro p h; simp [SyncCut.phaseObject] at h
  obtain ⟨u1, vs, st1, hp1, hh1⟩ := genK24P_fire_to v env hN hσ hcount run hpc
    (single_bump_fires (b := ⟨SyncCut.phaseObject ⟨r, [0]⟩ 128, .add, 1, .atomic .cta .release⟩)
      (by simp [eSync, SyncCut.half]) rfl hph hpend)
  obtain ⟨p1, hp1', -, -, hQ⟩ := hk vs
  rw [hp1'] at hp1
  have hQ' : SR1 v C N r tx p1 := hQ
  obtain ⟨u2, k2, st2, hp2, hk2⟩ := genK24P_seg_to v env hN hσ hcount (run_snoc run st1) hr htx hp1
    (h := eSync r tx (2 * 0 + 1)) (P := SR2 v C N r tx) hQ'
  exact ⟨_, u2, .cons st1 (.cons st2 (.nil _)), by simp, ⟨k2, hp2, hk2⟩, step_history st2 _ hh1⟩

/-- UNSIGNED (round 18). **From the cursor after the `DD:208` return to the patched-221 arrival**
(one or three steps): for `tx < N` the segment, the patched-220 load (it fires and continues under
pieces 1 and 2, `genK24P_load_any`) and the next segment; for `N ≤ tx` the segment alone. -/
theorem genK24P_fin_q4 (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hN128 : N ≤ 128) {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) {q : Cursor}
    (hpc : f.pc (genAgent r tx) = some (.ready (.ok q))) (hQ : Q4 v C N r tx q) :
    ∃ xs u, Run (genK24NLaunch (plan128 v) env σ₀ C N) f xs u ∧
      (∀ x ∈ xs, x = .agent (genAgent r tx)) ∧
      ∃ k, u.pc (genAgent r tx) = some (.waiting (eSync r tx (2 * 0)) [] k) ∧
        SyncRest (plan128 v) C N r tx 0 k := by
  by_cases hlt : tx < N
  · obtain ⟨u1, k1, st1, hp1, -⟩ := genK24P_seg_to v env hN hσ hcount run hr htx hpc
      (h := eLd r tx) (P := LdK v C N r tx) (fun σ' => (hQ σ').1 hlt)
    have run1 := run_snoc run st1
    obtain ⟨pend1, -, -⟩ := genK24P_run_inv v env hN hσ hcount run1
    have hfree := genK24P_noInit v env hN hσ hcount run1
    obtain ⟨final, vs, g⟩ := single_load (l := genK24NLaunch (plan128 v) env σ₀ C N)
      (a := genAgent r tx) (s := u1.toMachine) (x := eLd r tx) rfl rfl
      (by simp [AccessibleAt, Accessible, eLd, genAgent, Agent.rankOf])
      (not_inFlight_noInit hfree _) pend1
    have st2 := step.fire hp1 (genK24P_groups_within v env hN hσ hcount ((run_reach run1).1 _ _ hp1)) g
    obtain ⟨n, q', -, -, hq', hSF⟩ := genK24P_load_any v env hN hσ hcount hN128 run1 hr hlt hp1 h1 h2
    have hvs := fireGroup_load rfl rfl g
    obtain ⟨u3, k3, st3, hp3, hk3⟩ := genK24P_seg_to v env hN hσ hcount (run_snoc run1 st2) hr htx
      (q := q') (by simp [hvs]; exact hq') (h := eSync r tx (2 * 0))
      (P := SyncRest (plan128 v) C N r tx 0) (fun σ' => hSF σ')
    exact ⟨_, u3, .cons st1 (.cons st2 (.cons st3 (.nil _))), by simp, k3, hp3, hk3⟩
  · obtain ⟨u1, k1, st1, hp1, hk1⟩ := genK24P_seg_to v env hN hσ hcount run hr htx hpc
      (h := eSync r tx (2 * 0)) (P := SyncRest (plan128 v) C N r tx 0)
      (fun σ' => (hQ σ').2 (Nat.le_of_not_lt hlt))
    exact ⟨_, u1, .cons st1 (.nil _), by simp, k1, hp1, hk1⟩

/-- UNSIGNED (round 18). **The first pass of the finish block of one thread**: from its `DD:208`
return cursor, the `DD:208` return fires (every `DD:201` and release arrival is in), then the
patched-220 load and the patched-221 arrival run; the thread waits at the patched-221 return. -/
theorem genK24P_fin1 (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hN128 : N ≤ 128) {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) {q : Cursor}
    (hpc : f.pc (genAgent r tx) = some (.ready (.ok q))) (hQ : Q3 v C N r tx q)
    (hAR : ∀ r' tx', r' < N → tx' < 128 → tokA r' tx' ∈ f.history ∧ tokR r' tx' ∈ f.history) :
    ∃ xs u, Run (genK24NLaunch (plan128 v) env σ₀ C N) f xs u ∧
      (∀ x ∈ xs, x = .agent (genAgent r tx)) ∧
      (∃ k, u.pc (genAgent r tx) = some (.waiting (eSync r tx (2 * 0 + 1)) [] k) ∧
        SR2 v C N r tx k) ∧
      tokS r tx ∈ u.history := by
  obtain ⟨u1, k1, st1, hp1, hk1⟩ := genK24P_seg_to v env hN hσ hcount run hr htx hpc
    (h := eWait2 N r tx) (P := K3 v C N r tx) hQ
  have run1 := run_snoc run st1
  obtain ⟨pend1, -, -⟩ := genK24P_run_inv v env hN hσ hcount run1
  have hc0 : ∀ p, BlocksCut.counter 0 ≠ .word p := by intro p h; cases h
  have hge := genK24P_c0_ge2 v env hN hσ hcount run1 fun r' tx' hr' htx' =>
    ⟨step_history st1 _ (hAR r' tx' hr' htx').1, step_history st1 _ (hAR r' tx' hr' htx').2⟩
  rcases single_wait (l := genK24NLaunch (plan128 v) env σ₀ C N) (a := genAgent r tx)
      (s := u1.toMachine) (x := eWait2 N r tx) rfl rfl hc0 pend1 with hf | hb
  swap
  · exact absurd hge (blocked_singleton hb pend1 rfl hc0)
  obtain ⟨u2, vs, st2, hp2, -⟩ := genK24P_fire_to v env hN hσ hcount run1 hp1 hf
  obtain ⟨p, hp, -, hQ4⟩ := hk1 vs
  rw [hp] at hp2
  have run2 := run_snoc run1 st2
  obtain ⟨xs3, u3, ru3, hx3, k3, hp3, hk3⟩ :=
    genK24P_fin_q4 v env hN hσ hcount hN128 h1 h2 run2 hr htx hp2 hQ4
  obtain ⟨xs4, u4, ru4, hx4, hk4, hS⟩ :=
    genK24P_fin_sync v env hN hσ hcount (run_append run2 ru3) hr htx hp3 hk3
  refine ⟨_, u4, .cons st1 (.cons st2 (run_append ru3 ru4)), fun x hx => ?_, hk4, hS⟩
  simp only [List.mem_cons, List.mem_append] at hx
  rcases hx with rfl | rfl | hx | hx
  · rfl
  · rfl
  · exact hx3 x hx
  · exact hx4 x hx

/-- UNSIGNED (round 18). **The second pass of the finish block of one thread** (two steps): the
patched-221 return fires once all 128 threads of the rank have arrived, and the last segment
finishes the thread. -/
theorem genK24P_fin2 (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : f.pc (genAgent r tx) = some (.waiting (eSync r tx (2 * 0 + 1)) [] k))
    (hk : SR2 v C N r tx k) (hS : ∀ tx', tx' < 128 → tokS r tx' ∈ f.history) :
    ∃ xs u, Run (genK24NLaunch (plan128 v) env σ₀ C N) f xs u ∧
      (∀ x ∈ xs, x = .agent (genAgent r tx)) ∧ u.pc (genAgent r tx) = none := by
  obtain ⟨hpend, -, -⟩ := genK24P_run_inv v env hN hσ hcount run
  have hph : ∀ p, SyncCut.phaseObject ⟨r, [0]⟩ 128 ≠ .word p := by
    intro p h; simp [SyncCut.phaseObject] at h
  have hx : (eSync r tx (2 * 0 + 1)).event =
      .wait (SyncCut.phaseObject ⟨r, [0]⟩ 128) .ge 128 (.atomic .cta .acquire) := by
    simp [eSync, SyncCut.half]
  have hge := genK24P_phase_ge v env hN hσ hcount run hS
  rcases single_wait (l := genK24NLaunch (plan128 v) env σ₀ C N) (a := genAgent r tx)
      (s := f.toMachine) hx rfl hph hpend with hf | hb
  swap
  · exact absurd hge (blocked_singleton hb hpend hx hph)
  obtain ⟨u1, vs, st1, hp1, -⟩ := genK24P_fire_to v env hN hσ hcount run hpc hf
  obtain ⟨p, hp, hfin⟩ := hk vs
  rw [hp] at hp1
  obtain ⟨u2, st2⟩ := genK24P_seg_step v env hN hσ hcount (run_snoc run st1) hr htx hp1
  have hprog := genK24P_program (C := C) (plan128 v) env σ₀ hr htx
  refine ⟨_, u2, .cons st1 (.cons st2 (.nil _)), by simp, ?_⟩
  cases st2 with
  | segment atPC code owner access success =>
    rw [hp1] at atPC
    cases atPC
    simp only [Function.update_self, hprog]
    rw [hfin.2.2.2]; rfl
  | fire atPC => rw [hp1] at atPC; cases atPC

end Round18

/-- UNSIGNED (round 18). **Every thread at its `DD:208` return cursor** (under piece 1,
`K24SignalSymm` and `N ≤ 128`): a run of the generated launch after which every thread of every
rank is ready at `Q3`, with every `DD:201` arrival and every release arrival in the history (the
blocks of `genK24P_unfold` for every rank at chain position 2). -/
theorem genK24P_all_q3 (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (hsym : K24SignalSymm env) :
    ∃ sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
        ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f ∧
      ∀ r tx, r < N → tx < 128 →
        (∃ q, f.pc (genAgent r tx) = some (.ready (.ok q)) ∧ Q3 v C N r tx q) ∧
        tokA r tx ∈ f.history ∧ tokR r tx ∈ f.history := by
  classical
  let ag : Nat × Nat → Agent := fun p => genAgent p.1 p.2
  have hinj : Function.Injective ag := fun p p' e =>
    Prod.ext (genAgent_inj e).1 (genAgent_inj e).2
  let L1 := List.range N ×ˢ List.range 128
  have hall : L1.Nodup := List.nodup_range.product List.nodup_range
  have hm1 : ∀ p, p ∈ L1 ↔ p.1 < N ∧ p.2 < 128 := by
    rintro ⟨a, b⟩; simp [L1, List.mem_product]
  have hnd := List.Nodup.map hinj hall
  have pcst : ∀ {s t : Config (Except String Cursor)} {c : Agent} (p : Nat × Nat),
      step (genK24NLaunch (plan128 v) env σ₀ C N) s (.agent c) t → c ≠ ag p →
        t.pc (ag p) = s.pc (ag p) := fun p st h => step_pc_other st (Ne.symm h)
  obtain ⟨xs1, u1, ru1, -, hP1⟩ := run_each (s0 := (genK24NLaunch (plan128 v) env σ₀ C N).initial σ) ag
    (fun s p => p.1 < N ∧ p.2 < 128 ∧ s.pc (ag p) =
      some (.ready (.ok (Cursor.start (frame0 C N p.1 σ₀) (genBodyLP N p.2) []))))
    (fun s p => (∃ k, s.pc (ag p) = some (.waiting (eWait1 N p.1 p.2) [] k) ∧ K2 v C N p.1 p.2 k) ∧
      tokA p.1 p.2 ∈ s.history)
    (fun s t p c st hc => ⟨fun ⟨a, b, h⟩ => ⟨a, b, (pcst p st hc).trans h⟩,
      fun ⟨⟨k, h, hk⟩, hh⟩ => ⟨⟨k, (pcst p st hc).trans h, hk⟩, step_history st _ hh⟩⟩)
    (fun pre s p run ⟨hr, htx, hpc⟩ => genK24P_arrive v env hN hσ hcount run hr htx hpc)
    L1 hnd [] _ (.nil _) (fun p hp => by
      obtain ⟨hr, htx⟩ := (hm1 p).1 hp
      refine ⟨hr, htx, ?_⟩
      simp [Launch.initial, ag, (genK24P_thread_run_fill (C := C) v env hr hN htx hσ hcount).1])
  have hA1 : ∀ r tx, r < N → tx < 128 → tokA r tx ∈ u1.history :=
    fun r tx hr htx => (hP1 (r, tx) ((hm1 _).2 ⟨hr, htx⟩)).2
  obtain ⟨xs2, u2, ru2, -, hP2⟩ := run_each (s0 := (genK24NLaunch (plan128 v) env σ₀ C N).initial σ) ag
    (fun s p => (∃ k, s.pc (ag p) = some (.waiting (eWait1 N p.1 p.2) [] k) ∧ K2 v C N p.1 p.2 k) ∧
      ∀ r tx, r < N → tx < 128 → tokA r tx ∈ s.history)
    (fun s p => ∃ q, s.pc (ag p) = some (.ready (.ok q)) ∧ Q2 v C N p.1 p.2 q)
    (fun s t p c st hc => ⟨fun ⟨⟨k, h, hk⟩, hh⟩ => ⟨⟨k, (pcst p st hc).trans h, hk⟩,
        fun r tx hr htx => step_history st _ (hh r tx hr htx)⟩,
      fun ⟨q, h, hq⟩ => ⟨q, (pcst p st hc).trans h, hq⟩⟩)
    (fun pre s p run ⟨⟨k, hpc, hk⟩, hA⟩ => by
      obtain ⟨u, st, q, hq, hQ⟩ := genK24P_wait1 v env hN hσ hcount run hpc hk hA
      exact ⟨[.agent (ag p)], u, .cons st (.nil _), by simp, q, hq, hQ⟩)
    L1 hnd xs1 u1 ru1 (fun p hp => ⟨(hP1 p hp).1, hA1⟩)
  obtain ⟨xs3, u3, ru3, -, hP3⟩ := run_each (s0 := (genK24NLaunch (plan128 v) env σ₀ C N).initial σ) ag
    (fun s p => p.1 < N ∧ p.2 < 128 ∧ ∃ q, s.pc (ag p) = some (.ready (.ok q)) ∧ Q2 v C N p.1 p.2 q)
    (fun s p => ∃ k, s.pc (ag p) = some (.waiting (eRel p.1 p.2) [] k) ∧ K2' v C N p.1 p.2 k)
    (fun s t p c st hc => ⟨fun ⟨a, b, q, h, hq⟩ => ⟨a, b, q, (pcst p st hc).trans h, hq⟩,
      fun ⟨k, h, hk⟩ => ⟨k, (pcst p st hc).trans h, hk⟩⟩)
    (fun pre s p run ⟨hr, htx, q, hq, hQ⟩ =>
      genK24P_to_rel v env hN hσ hcount hN128 h1 hsym run hr htx hq hQ)
    L1 hnd (xs1 ++ xs2) u2 (run_append ru1 ru2)
    (fun p hp => ⟨((hm1 p).1 hp).1, ((hm1 p).1 hp).2, hP2 p hp⟩)
  obtain ⟨xs4, u4, ru4, -, hP4⟩ := run_each (s0 := (genK24NLaunch (plan128 v) env σ₀ C N).initial σ) ag
    (fun s p => ∃ k, s.pc (ag p) = some (.waiting (eRel p.1 p.2) [] k) ∧ K2' v C N p.1 p.2 k)
    (fun s p => (∃ q, s.pc (ag p) = some (.ready (.ok q)) ∧ Q3 v C N p.1 p.2 q) ∧
      tokR p.1 p.2 ∈ s.history)
    (fun s t p c st hc => ⟨fun ⟨k, h, hk⟩ => ⟨k, (pcst p st hc).trans h, hk⟩,
      fun ⟨⟨q, h, hq⟩, hh⟩ => ⟨⟨q, (pcst p st hc).trans h, hq⟩, step_history st _ hh⟩⟩)
    (fun pre s p run ⟨k, hpc, hk⟩ => by
      obtain ⟨u, st, hq, hR⟩ := genK24P_rel_q3 v env hN hσ hcount run hpc hk
      exact ⟨[.agent (ag p)], u, .cons st (.nil _), by simp, hq, hR⟩)
    L1 hnd (xs1 ++ xs2 ++ xs3) u3 (run_append (run_append ru1 ru2) ru3) hP3
  refine ⟨_, u4, run_append (run_append (run_append ru1 ru2) ru3) ru4, fun r tx hr htx => ?_⟩
  have hp := (hm1 (r, tx)).2 ⟨hr, htx⟩
  exact ⟨(hP4 _ hp).1, run_hist (run_append (run_append ru2 ru3) ru4) _ (hA1 r tx hr htx),
    (hP4 _ hp).2⟩

/-- UNSIGNED (round 18). **The finish block of a set of ranks** (under pieces 1 and 2). Let `L`
list, without repeats, every thread of some ranks (with each listed thread, all 128 threads of its
rank). From a reachable state in which every listed thread is ready at its `DD:208` return cursor
and every `DD:201` and release arrival is in the history, steps of the listed threads alone run
every listed thread to its finish: first every thread to its patched-221 return
(`genK24P_fin1`), then every return (`genK24P_fin2`). -/
theorem genK24P_finish_block (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (L : List (Nat × Nat)) (hnd : L.Nodup) (hLb : ∀ p ∈ L, p.1 < N ∧ p.2 < 128)
    (hLc : ∀ p ∈ L, ∀ tx, tx < 128 → (p.1, tx) ∈ L) {pre : Schedule}
    {s : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre s)
    (hq : ∀ p ∈ L, ∃ q, s.pc (genAgent p.1 p.2) = some (.ready (.ok q)) ∧ Q3 v C N p.1 p.2 q)
    (hAR : ∀ r tx, r < N → tx < 128 → tokA r tx ∈ s.history ∧ tokR r tx ∈ s.history) :
    ∃ xs u, Run (genK24NLaunch (plan128 v) env σ₀ C N) s xs u ∧
      (∀ x ∈ xs, ∃ p ∈ L, x = .agent (genAgent p.1 p.2)) ∧
      ∀ p ∈ L, u.pc (genAgent p.1 p.2) = none := by
  let ag : Nat × Nat → Agent := fun p => genAgent p.1 p.2
  have hinj : Function.Injective ag := fun p p' e =>
    Prod.ext (genAgent_inj e).1 (genAgent_inj e).2
  have hnd' := List.Nodup.map hinj hnd
  have pcst : ∀ {s t : Config (Except String Cursor)} {c : Agent} (p : Nat × Nat),
      step (genK24NLaunch (plan128 v) env σ₀ C N) s (.agent c) t → c ≠ ag p →
        t.pc (ag p) = s.pc (ag p) := fun p st h => step_pc_other st (Ne.symm h)
  obtain ⟨xs1, u1, ru1, hx1, hP1⟩ := run_each (s0 := (genK24NLaunch (plan128 v) env σ₀ C N).initial σ) ag
    (fun s p => p.1 < N ∧ p.2 < 128 ∧
      (∃ q, s.pc (ag p) = some (.ready (.ok q)) ∧ Q3 v C N p.1 p.2 q) ∧
      ∀ r tx, r < N → tx < 128 → tokA r tx ∈ s.history ∧ tokR r tx ∈ s.history)
    (fun s p => (∃ k, s.pc (ag p) = some (.waiting (eSync p.1 p.2 (2 * 0 + 1)) [] k) ∧
      SR2 v C N p.1 p.2 k) ∧ tokS p.1 p.2 ∈ s.history)
    (fun s t p c st hc => ⟨fun ⟨a, b, ⟨q, h, hq⟩, hh⟩ => ⟨a, b, ⟨q, (pcst p st hc).trans h, hq⟩,
        fun r tx hr htx => ⟨step_history st _ (hh r tx hr htx).1, step_history st _ (hh r tx hr htx).2⟩⟩,
      fun ⟨⟨k, h, hk⟩, hh⟩ => ⟨⟨k, (pcst p st hc).trans h, hk⟩, step_history st _ hh⟩⟩)
    (fun pre s p run ⟨hr, htx, ⟨q, hpc, hQ⟩, hAR⟩ =>
      genK24P_fin1 v env hN hσ hcount hN128 h1 h2 run hr htx hpc hQ hAR)
    L hnd' pre s run (fun p hp => ⟨(hLb p hp).1, (hLb p hp).2, hq p hp, hAR⟩)
  obtain ⟨xs2, u2, ru2, hx2, hP2⟩ := run_each (s0 := (genK24NLaunch (plan128 v) env σ₀ C N).initial σ) ag
    (fun s p => p.1 < N ∧ p.2 < 128 ∧
      (∃ k, s.pc (ag p) = some (.waiting (eSync p.1 p.2 (2 * 0 + 1)) [] k) ∧ SR2 v C N p.1 p.2 k) ∧
      ∀ tx, tx < 128 → tokS p.1 tx ∈ s.history)
    (fun s p => s.pc (ag p) = none)
    (fun s t p c st hc => ⟨fun ⟨a, b, ⟨k, h, hk⟩, hh⟩ => ⟨a, b, ⟨k, (pcst p st hc).trans h, hk⟩,
        fun tx htx => step_history st _ (hh tx htx)⟩,
      fun h => (pcst p st hc).trans h⟩)
    (fun pre s p run ⟨hr, htx, ⟨k, hpc, hk⟩, hS⟩ =>
      genK24P_fin2 v env hN hσ hcount run hr htx hpc hk hS)
    L hnd' (pre ++ xs1) u1 (run_append run ru1)
    (fun p hp => ⟨(hLb p hp).1, (hLb p hp).2, (hP1 p hp).1,
      fun tx htx => (hP1 (p.1, tx) (hLc p hp tx htx)).2⟩)
  refine ⟨_, u2, run_append ru1 ru2, fun x hx => ?_, hP2⟩
  rcases List.mem_append.1 hx with hx | hx
  · exact hx1 x hx
  · exact hx2 x hx

/-- UNSIGNED (round 18). **The rank-local finish block** (task item 1): the 128 threads of one rank
`r`, from their `DD:208` return cursors, run the `DD:208` return, the patched-220 load and patched
221 to their finish by their own steps alone, once every `DD:201` and release arrival is in. -/
theorem genK24P_rank_finish (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    {r : Nat} (hr : r < N) {pre : Schedule} {s : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre s)
    (hq : ∀ tx, tx < 128 → ∃ q, s.pc (genAgent r tx) = some (.ready (.ok q)) ∧ Q3 v C N r tx q)
    (hAR : ∀ r tx, r < N → tx < 128 → tokA r tx ∈ s.history ∧ tokR r tx ∈ s.history) :
    ∃ xs u, Run (genK24NLaunch (plan128 v) env σ₀ C N) s xs u ∧
      (∀ x ∈ xs, ∃ tx, tx < 128 ∧ x = .agent (genAgent r tx)) ∧
      ∀ tx, tx < 128 → u.pc (genAgent r tx) = none := by
  have hm : ∀ p, p ∈ (List.range 128).map (fun tx => (r, tx)) ↔ p.1 = r ∧ p.2 < 128 := by
    rintro ⟨a, b⟩; simp only [List.mem_map, List.mem_range, Prod.mk.injEq]
    constructor
    · rintro ⟨tx, htx, rfl, rfl⟩; exact ⟨rfl, htx⟩
    · rintro ⟨rfl, hb⟩; exact ⟨b, hb, rfl, rfl⟩
  obtain ⟨xs, u, ru, hx, hu⟩ := genK24P_finish_block v env hN hσ hcount hN128 h1 h2
    ((List.range 128).map (fun tx => (r, tx)))
    (List.nodup_range.map fun a b e => (Prod.mk.inj e).2)
    (fun p hp => by obtain ⟨e, h⟩ := (hm p).1 hp; exact ⟨e ▸ hr, h⟩)
    (fun p hp tx htx => (hm _).2 ⟨((hm p).1 hp).1, htx⟩) run
    (fun p hp => by
      obtain ⟨a, b⟩ := p
      obtain ⟨e, h⟩ := (hm _).1 hp
      simp only at e h ⊢; subst e; exact hq b h) hAR
  refine ⟨xs, u, ru, fun x hx' => ?_, fun tx htx => hu (r, tx) ((hm _).2 ⟨rfl, htx⟩)⟩
  obtain ⟨p, hp, e⟩ := hx x hx'
  obtain ⟨rfl, h⟩ := (hm p).1 hp
  exact ⟨p.2, h, e⟩

/-- UNSIGNED (round 18). **The converse of the fold for every chain assignment** (under pieces 1
and 2, `K24SignalSymm` and `N ≤ 128`). For every assignment `T` of chain positions `≤ 3` to the
ranks in which a rank at 3 has every rank at `≥ 2` (the condition of `hand_targets`), there is a
run of the generated launch whose fold has rank `r` at `T r`. Assignments within `≤ 2` are
`genK24P_unfold`. Otherwise every rank is at `2` or `3`: the run brings every thread to its
`DD:208` return cursor (`genK24P_all_q3`), then runs the finish block of the ranks at 3
(`genK24P_finish_block`); the threads of the ranks at 2 keep their cursor. -/
theorem genK24P_unfold3 (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (hsym : K24SignalSymm env) (T : Nat → Nat) (hT : ∀ r, r < N → T r ≤ 3)
    (hdone : ∀ r, r < N → 3 ≤ T r → ∀ r', r' < N → 2 ≤ T r') :
    ∃ sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
        ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f ∧
      ∀ r, r < N → rankPos N f r = T r := by
  classical
  by_cases hle : ∀ r, r < N → T r ≤ 2
  · exact genK24P_unfold v env hN hσ hcount hN128 h1 hsym T hle
  push Not at hle
  obtain ⟨r0, hr0, h30⟩ := hle
  have h2all : ∀ r, r < N → 2 ≤ T r := fun r hr => hdone r0 hr0 (by omega) r hr
  obtain ⟨sched, f, run, hall⟩ := genK24P_all_q3 v env hN hσ hcount hN128 h1 hsym (C := C)
  let L := (List.range N ×ˢ List.range 128).filter fun p => decide (3 ≤ T p.1)
  have hmL : ∀ p, p ∈ L ↔ (p.1 < N ∧ p.2 < 128) ∧ 3 ≤ T p.1 := by
    rintro ⟨a, b⟩; simp [L, List.mem_filter, List.mem_product]
  obtain ⟨xs, u, ru, hxs, hu⟩ := genK24P_finish_block v env hN hσ hcount hN128 h1 h2 L
    ((List.nodup_range.product List.nodup_range).filter _)
    (fun p hp => ((hmL p).1 hp).1)
    (fun p hp tx htx => (hmL _).2 ⟨⟨((hmL p).1 hp).1.1, htx⟩, ((hmL p).1 hp).2⟩) run
    (fun p hp => (hall p.1 p.2 ((hmL p).1 hp).1.1 ((hmL p).1 hp).1.2).1)
    (fun r tx hr htx => (hall r tx hr htx).2)
  refine ⟨_, u, run_append run ru, fun r hr => ?_⟩
  by_cases h3r : 3 ≤ T r
  · have hT3 : T r = 3 := by have := hT r hr; omega
    rw [hT3]
    refine le_antisymm ((rankPos_le N u r (tx := 0) (by decide)).trans (chainPos_le _))
      (le_rankPos fun tx htx => ?_)
    have hn := hu (r, tx) ((hmL _).2 ⟨⟨hr, htx⟩, h3r⟩)
    simp [handImg, handPC, hn, chainPos]
  · have hT2 : T r = 2 := by have := h2all r hr; omega
    rw [hT2]
    have hpc : ∀ tx, tx < 128 → u.pc (genAgent r tx) = f.pc (genAgent r tx) := fun tx htx =>
      run_preserve (fun w => w.pc (genAgent r tx) = f.pc (genAgent r tx))
        (fun c => ∃ b ∈ L, c = genAgent b.1 b.2)
        (fun w t c ⟨b, hb, e⟩ st hq => (step_pc_other st (by
          rw [e]; intro he
          have := (genAgent_inj he).1
          exact h3r (this ▸ ((hmL b).1 hb).2))).trans hq) ru
        (fun x hx => by obtain ⟨b, hb, e⟩ := hxs x hx; exact ⟨_, e, b, hb, rfl⟩) rfl
    have hlive : u.pc (genAgent r 0) ≠ none := by
      rw [hpc 0 (by decide)]
      obtain ⟨q, hq, -⟩ := (hall r 0 hr (by decide)).1
      simp [hq]
    have hup := (rankPos_le N u r (tx := 0) (by decide)).trans (img_live hlive)
    have hlo : 2 ≤ rankPos N u r :=
      le_rankPos fun tx htx => img_ge2 (run_hist ru _ (hall r tx hr htx).2.2)
    omega

/-- UNSIGNED (round 18). **The fold and its converse, for every chain assignment that the hand
model reaches** (`hand_targets`: a rank at 3 has every rank at `≥ 2`), under pieces 1 and 2,
`K24SignalSymm` and `N ≤ 128`. This extends `genK24P_fold_converse` (positions `≤ 2`) to
assignments that mix positions 2 and 3. -/
theorem genK24P_fold_converse3 (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (hsym : K24SignalSymm env) {vv : NotifyVariant} (hvv : vv.symmetric = Bool.true)
    (σ' : DistState) (T : Fin N → Nat) (hT : ∀ r, T r ≤ 3) (hdone : ∀ r, 3 ≤ T r → ∀ r', 2 ≤ T r') :
    (∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ') xs g ∧
      ∀ r, g.pc (notifyAgent r) = some (.ready (posPC (T r)))) ∧
    ∃ sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
        ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f ∧
      ∀ r : Fin N, rankPos N f r.val = T r := by
  refine ⟨hand_targets hvv σ' T hdone, ?_⟩
  obtain ⟨sched, f, run, hf⟩ := genK24P_unfold3 v env hN hσ hcount hN128 h1 h2 hsym
    (fun r => if h : r < N then T ⟨r, h⟩ else 0)
    (fun r hr => by simp only [hr, dite_true]; exact hT _)
    (fun r hr h3 r' hr' => by simp only [hr, hr', dite_true] at h3 ⊢; exact hdone _ h3 _)
  exact ⟨sched, f, run, fun r => by simpa [r.isLt] using hf r.val r.isLt⟩

/-! ## Round 18: hand states with a rank agent between the two steps of a hand edge (UNSIGNED)

A hand edge is two steps of the rank agent: a segment step from `.ready p` to `.waiting h [] k`
(idle: it changes neither memory nor trace) and the fire step of the group. A hand state with some
rank agents between the two steps of the edge out of their chain position has the memory and trace
of the hand state `g0` with those agents still ready. The fold (`genK24P_fold`) produces only hand
states with every rank agent ready, so it never produces such a state itself: the state has the
memory and trace of `g0`, which is the hand state the fold gives for the same chain assignment.
`hand_mid_targets` shows the hand model reaches every such state. -/

/-- UNSIGNED (round 18). The edge out of chain position `n ≤ 2` is one group with no tail. -/
theorem posPC_emits (N : Nat) (vv : NotifyVariant) (r : Fin N) {n : Nat} (hn : n ≤ 2) :
    ∃ h k, k24Next N vv Bool.false r (posPC n) = .emitGroup h [] k := by
  rcases (show n = 0 ∨ n = 1 ∨ n = 2 by omega) with rfl | rfl | rfl <;> exact ⟨_, _, rfl⟩

/-- UNSIGNED (round 18). **Every hand state with rank agents between the two steps of a hand
edge.** For every chain assignment `T` that `hand_targets` reaches and every set `W` of ranks at
positions `≤ 2`, the hand model reaches a state `g0` with every rank agent ready at `posPC (T r)`,
and from it, by idle segment steps of the agents in `W`, a state `g` with the same memory and trace
in which each agent in `W` waits at the group of the edge out of `posPC (T r)` and every other
agent is still ready at `posPC (T r)`. (Rank agents at position 3 are done and have no edge.) -/
theorem hand_mid_targets {N : Nat} {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true)
    (σ : DistState) (T : Fin N → Nat) (hdone : ∀ r, 3 ≤ T r → ∀ r', 2 ≤ T r')
    (W : Fin N → Bool) (hW : ∀ r, W r = Bool.true → T r ≤ 2) :
    ∃ xs g0 ys g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g0 ∧
      (∀ r, g0.pc (notifyAgent r) = some (.ready (posPC (T r)))) ∧
      Run (repairedK24Launch N vv) g0 ys g ∧ g.mem = g0.mem ∧ g.trace = g0.trace ∧
      ∀ r, (W r = Bool.true → ∃ h k, k24Next N vv Bool.false r (posPC (T r)) = .emitGroup h [] k ∧
          g.pc (notifyAgent r) = some (.waiting h [] k)) ∧
        (W r = Bool.false → g.pc (notifyAgent r) = some (.ready (posPC (T r)))) := by
  classical
  obtain ⟨xs, g0, run0, hg0⟩ := hand_targets hsym σ T hdone
  have sl := k24_singleton N vv Bool.false
  have P : ∀ m, ∃ ys g, Run (repairedK24Launch N vv) g0 ys g ∧ g.mem = g0.mem ∧
      g.trace = g0.trace ∧ ∀ r : Fin N,
        ((r.val < m ∧ W r = Bool.true) → ∃ h k,
          k24Next N vv Bool.false r (posPC (T r)) = .emitGroup h [] k ∧
          g.pc (notifyAgent r) = some (.waiting h [] k)) ∧
        (¬ (r.val < m ∧ W r = Bool.true) → g.pc (notifyAgent r) = some (.ready (posPC (T r)))) := by
    intro m
    induction m with
    | zero => exact ⟨[], g0, .nil _, rfl, rfl, fun r => ⟨fun h => absurd h.1 (Nat.not_lt_zero _),
        fun _ => hg0 r⟩⟩
    | succ m ih =>
      obtain ⟨ys, g, ry, hm, ht, hg⟩ := ih
      by_cases hw : ∃ hmN : m < N, W ⟨m, hmN⟩ = Bool.true
      · obtain ⟨hmN, hwm⟩ := hw
        have hat : g.pc (notifyAgent ⟨m, hmN⟩) = some (.ready (posPC (T ⟨m, hmN⟩))) :=
          (hg ⟨m, hmN⟩).2 fun h => Nat.lt_irrefl _ h.1
        obtain ⟨h, k, hnx⟩ := posPC_emits N vv ⟨m, hmN⟩ (hW _ hwm)
        have hnx' : ((repairedK24Launch N vv).program (notifyAgent ⟨m, hmN⟩)).next
            (posPC (T ⟨m, hmN⟩)) g.mem = .emitGroup h [] k := by
          simpa [k24Launch] using hnx
        have st := sl.step_segment (Run.trans run0 ry) hat
        refine ⟨ys ++ [.agent (notifyAgent ⟨m, hmN⟩)], _, run_append ry (.cons st (.nil _)), ?_,
          ?_, fun r => ?_⟩
        · exact hm
        · rw [← ht]; simp [Machine.trace, Occurrence.event?]
        · by_cases hr : r = ⟨m, hmN⟩
          · subst hr
            exact ⟨fun _ => ⟨h, k, hnx, by simp [hnx', VeriTile.Dist.Next.cursor]⟩,
              fun hn => absurd ⟨Nat.lt_succ_self m, hwm⟩ hn⟩
          · have hne : notifyAgent r ≠ notifyAgent ⟨m, hmN⟩ := fun e => hr (notifyAgent_injective e)
            have hv : r.val ≠ m := fun e => hr (Fin.ext e)
            have e : (r.val < m + 1 ∧ W r = Bool.true) ↔ (r.val < m ∧ W r = Bool.true) := by
              constructor <;> rintro ⟨a, b⟩ <;> exact ⟨by omega, b⟩
            simp only [Function.update_of_ne hne]
            rw [e]; exact hg r
      · refine ⟨ys, g, ry, hm, ht, fun r => ?_⟩
        have e : (r.val < m + 1 ∧ W r = Bool.true) ↔ (r.val < m ∧ W r = Bool.true) := by
          constructor
          · rintro ⟨a, b⟩
            refine ⟨?_, b⟩
            rcases Nat.lt_succ_iff_lt_or_eq.1 a with a | a
            · exact a
            · subst a; exact absurd ⟨r.isLt, by simpa using b⟩ hw
          · rintro ⟨a, b⟩; exact ⟨by omega, b⟩
        rw [e]; exact hg r
  obtain ⟨ys, g, ry, hm, ht, hg⟩ := P N
  exact ⟨xs, g0, ys, g, run0, hg0, ry, hm, ht, fun r =>
    ⟨fun hw => (hg r).1 ⟨r.isLt, hw⟩, fun hw => (hg r).2 fun h => by simp [hw] at h⟩⟩

/-- UNSIGNED (round 18). **The converse of the fold with rank agents between the two steps of a
hand edge** (under pieces 1 and 2, `K24SignalSymm` and `N ≤ 128`): for every reachable chain
assignment `T` and set `W` of ranks at positions `≤ 2`, the hand model reaches the state with the
agents in `W` waiting mid-edge (same memory and trace as the ready state), and the generated launch
has a run whose fold is `T`. -/
theorem genK24P_fold_converse_mid (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128)
    {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (hsym : K24SignalSymm env) {vv : NotifyVariant} (hvv : vv.symmetric = Bool.true)
    (σ' : DistState) (T : Fin N → Nat) (hT : ∀ r, T r ≤ 3) (hdone : ∀ r, 3 ≤ T r → ∀ r', 2 ≤ T r')
    (W : Fin N → Bool) (hW : ∀ r, W r = Bool.true → T r ≤ 2) :
    (∃ xs g0 ys g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ') xs g0 ∧
      (∀ r, g0.pc (notifyAgent r) = some (.ready (posPC (T r)))) ∧
      Run (repairedK24Launch N vv) g0 ys g ∧ g.mem = g0.mem ∧ g.trace = g0.trace ∧
      ∀ r, (W r = Bool.true → ∃ h k, k24Next N vv Bool.false r (posPC (T r)) = .emitGroup h [] k ∧
          g.pc (notifyAgent r) = some (.waiting h [] k)) ∧
        (W r = Bool.false → g.pc (notifyAgent r) = some (.ready (posPC (T r))))) ∧
    ∃ sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
        ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f ∧
      ∀ r : Fin N, rankPos N f r.val = T r :=
  ⟨hand_mid_targets hvv σ' T hdone W hW,
    (genK24P_fold_converse3 v env hN hσ hcount hN128 h1 h2 hsym hvv σ' T hT hdone).2⟩

/-! ## Round 18: the value-map bridge for every `0 < C` (UNSIGNED)

The `RingChannelZero` cells of `AfterNotifyCachedDispatchFrame` are exactly the hand control
words, and the frame names only `rank_prefix_matrix`, `recv_topk_idx` and `recv_topk_weights`. The
extra cleared cells of `1 < C` are none of these, so the bridge through `ctrlNat` holds for every
`0 < C`. -/

/-- UNSIGNED (round 18). **The postcondition through the value map, for every `0 < C`** (the
round-14 `genK24P_post_mapped_c1` at `C = 1`). Under `NumRanksCells env.cells` and
`σ.numRanks = N`, every complete run of the generated launch from `σ` ends in a memory that, read
through `ctrlNat` on the hand control words, meets the hand-model frame predicate `AfterNotifyCachedDispatchFrame N σ`
(unsigned; signing this theorem freezes it and the other 10 `NotifyRepairContract` definitions of
its closure for the first time).
The predicate says nothing about the extra cleared cells of `1 < C`. -/
theorem genK24P_post_mapped (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hC : 0 < C)
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) (hc : Complete f) :
    AfterNotifyCachedDispatchFrame N σ (ctrlNat N f.mem) := by
  have h := genK24P_post v env hN hσ hcount hC run hc
  have hz : ∀ s d : Fin N, ∀ slot : Fin 4,
      (ctrlNat N f.mem).cell (ctrlAddr s.val d.val slot) = .of .nat 0 := fun s d slot => by
    rw [ctrlNat_on ⟨s, d, slot, rfl⟩, h.1 s d slot]; exact natOfIntCell_zeroCell _ _ _ _
  refine ⟨(genK24P_run_numRanks v env hN hσ hcount hw run).trans hnum,
    fun s d => ⟨hz s d 0, hz s d 1, hz s d 2, hz s d 3⟩, fun s d => ?_, fun d row j => ?_,
    fun d row j => ?_⟩
  · rw [ctrlNat_off (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_rankPrefixAddr _ _ _ _ slot heq.symm)]
    exact h.2.2.2.1 s d
  · rw [ctrlNat_off (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_recvTopkIdxAddr _ _ _ _ _ slot heq.symm)]
    exact h.2.2.2.2.1 d row j
  · rw [ctrlNat_off
      (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_recvTopkWeightAddr _ _ _ _ _ slot heq.symm)]
    exact h.2.2.2.2.2 d row j

/-- UNSIGNED (round 18). The wrapper's complete runs meet the postcondition through the value map,
for every `0 < C`. -/
theorem k24Wrap_post_mapped (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hC : 0 < C)
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N) {sched : Schedule}
    {f : Config (K24RPC v env σ₀ C N)}
    (run : Run (k24WrapLaunch v env σ₀ C N) ((k24WrapLaunch v env σ₀ C N).initial σ) sched f)
    (hc : Complete f) : AfterNotifyCachedDispatchFrame N σ (ctrlNat N f.mem) := by
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim (k24Wrap_initial_rel v env σ₀ C N σ) run
  have hm : f.mem = f'.mem := congrArg Machine.mem hR.1
  rw [hm]
  exact genK24P_post_mapped v env hN hσ hcount hC hw hnum run' (k24Wrap_complete hR hc)

/-! ## CANDIDATE (round 18, owner option (d)): an `ImplementsAll` for the wrapper

CANDIDATE, PENDING THE OWNER'S CHOICE (owner option (d)), NO CLAIM. -/

/-- CANDIDATE, PENDING THE OWNER'S CHOICE (owner option (d)); NOT A LEDGER CLAIM. **`ImplementsAll`
for the wrapper, for every `0 < C`**, with the hand frame read through the value map `ctrlNat` (the
generated clears write the int32 zero cell, the hand model the natural number 0,
`zeroCell_ne_nat0`). `Safe` is the candidate `SoundLaunch` value, `k24Wrap_drf` and
`k24Wrap_not_fault`; the postcondition is `k24Wrap_post_mapped`. -/
theorem k24Wrap_implementsAll_candidate (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N : Nat} (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hN128 : N ≤ 128) (hC : 0 < C) (hg : K24GridRank env N)
    (hro : K24Roster N (genK24NLaunch (plan128 v) env σ₀ C N))
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N))
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N)
    (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ) (hsym : K24SignalSymm env) :
    ImplementsAll (k24WrapLaunch v env σ₀ C N) σ
      (fun f => AfterNotifyCachedDispatchFrame N σ (ctrlNat N f.mem)) :=
  ⟨⟨k24Wrap_soundLaunch_candidate v env hN hσ hcount hg hro hinit,
      k24Wrap_drf v env hN hσ hcount σ,
      fun _ _ run => k24Wrap_not_fault v env hN hσ hcount hN128 h1 h2 hsym run⟩,
    fun _ _ run hc => k24Wrap_post_mapped v env hN hσ hcount hC hw hnum run hc⟩

#axiomsClean run_hist
#axiomsClean genK24P_c0_ge2
#axiomsClean genK24P_phase_ge
#axiomsClean genK24P_rel_q3
#axiomsClean genK24P_fin_sync
#axiomsClean genK24P_fin_q4
#axiomsClean genK24P_fin1
#axiomsClean genK24P_fin2
#axiomsClean genK24P_all_q3
#axiomsClean genK24P_finish_block
#axiomsClean genK24P_rank_finish
#axiomsClean genK24P_unfold3
#axiomsClean genK24P_fold_converse3
#axiomsClean posPC_emits
#axiomsClean hand_mid_targets
#axiomsClean genK24P_fold_converse_mid
#axiomsClean genK24P_post_mapped
#axiomsClean k24Wrap_post_mapped
#axiomsClean k24Wrap_implementsAll_candidate

#print axioms run_hist
#print axioms genK24P_c0_ge2
#print axioms genK24P_phase_ge
#print axioms genK24P_rel_q3
#print axioms genK24P_fin_sync
#print axioms genK24P_fin_q4
#print axioms genK24P_fin1
#print axioms genK24P_fin2
#print axioms genK24P_all_q3
#print axioms genK24P_finish_block
#print axioms genK24P_rank_finish
#print axioms genK24P_unfold3
#print axioms genK24P_fold_converse3
#print axioms posPC_emits
#print axioms hand_mid_targets
#print axioms genK24P_fold_converse_mid
#print axioms genK24P_post_mapped
#print axioms k24Wrap_post_mapped
#print axioms k24Wrap_implementsAll_candidate

/-! ## Round 19: hand states with a rank agent at an inner `.zeroCtrl s slot` position (UNSIGNED)

The fold sends each rank to `posPC (rankPos N f r)`, so its hand states have every rank agent at
`.zeroCtrl 0 0`, `.barrierArrive`, `.barrierWait` or `.done`. The hand model also reaches states
with a rank agent at an inner `.zeroCtrl s slot` (between its `4 N` clear edges), ready or
mid-edge. Such an agent is at chain position 0. `AtChain N n q` names the hand positions at chain
position `n`, and `genK24P_fold_converse_inner` extends the converse of the fold to them: the hand
model reaches the state, and the generated launch has a run whose fold has the same chain
positions. The memory of such a hand state differs from the ready state at `.zeroCtrl 0 0` on the
control words the agent has already cleared; the converse matches chain positions, not memory. -/

/-- UNSIGNED (round 19). A hand position at chain position `n`: `posPC n`, or for `n = 0` any
`.zeroCtrl s slot` with `s < N`. -/
def AtChain (N n : Nat) (q : K24PC) : Prop :=
  q = posPC n ∨ (n = 0 ∧ ∃ s slot, s < N ∧ q = .zeroCtrl s slot)

/-- UNSIGNED (round 19). A hand position at chain position `n ≤ 3` is at chain position `n`. -/
theorem atChain_pos {N n : Nat} {q : K24PC} (hn : n ≤ 3) (hq : AtChain N n q) : chainPos q = n := by
  rcases hq with rfl | ⟨rfl, s, slot, -, rfl⟩
  · rw [chainPos_posPC]; omega
  · rfl

/-- UNSIGNED (round 19). The edge out of a hand position at chain position `n ≤ 2` is one group
with no tail. -/
theorem atChain_emits (N : Nat) (vv : NotifyVariant) (r : Fin N) {n : Nat} {q : K24PC}
    (hn : n ≤ 2) (hq : AtChain N n q) : ∃ h k, k24Next N vv Bool.false r q = .emitGroup h [] k := by
  rcases hq with rfl | ⟨-, s, slot, -, rfl⟩
  · exact posPC_emits N vv r hn
  · exact ⟨_, _, rfl⟩

/-- UNSIGNED (round 19). **A prefix of `zero_path`.** The hand rank program walks from
`.zeroCtrl 0 0` to every `.zeroCtrl s slot` with `s < N`. -/
theorem zero_prefix (N : Nat) (v : NotifyVariant) (rr : Fin N) :
    ∀ n s (slot : Fin 4), 4 * s + slot.val = n → s < N →
      Relation.ReflTransGen (HandEdge N v rr) (.zeroCtrl 0 ⟨0, by decide⟩) (.zeroCtrl s slot) := by
  intro n
  induction n with
  | zero =>
    rintro s ⟨sl, hsl⟩ h _
    obtain rfl : s = 0 := by simp at h; omega
    obtain rfl : sl = 0 := by simp at h; omega
    exact .refl
  | succ n ih =>
    rintro s ⟨sl, hsl⟩ h hs
    simp only at h
    rcases Nat.eq_zero_or_pos sl with rfl | hpos
    · obtain ⟨s', rfl⟩ : ∃ s', s = s' + 1 := ⟨s - 1, by omega⟩
      refine (ih s' ⟨3, by decide⟩ (by simp; omega) (by omega)).tail ⟨_, _, _, rfl, fun _ => ?_⟩
      simp [hs]
    · obtain ⟨sl', rfl⟩ : ∃ sl', sl = sl' + 1 := ⟨sl - 1, by omega⟩
      refine (ih s ⟨sl', by omega⟩ (by simp; omega) hs).tail ⟨_, _, _, rfl, fun _ => ?_⟩
      simp [hsl]

/-- UNSIGNED (round 19). **Every hand state with rank agents ready at inner `.zeroCtrl`
positions.** For every chain assignment `T` that `hand_targets` reaches and every choice `Q` of a
hand position `AtChain N (T r) (Q r)` per rank, the hand model reaches the state with each rank
agent ready at `Q r`: from the state of `hand_targets`, each rank with an inner position walks
the prefix `zero_prefix` of its clear edges (`hand_path_run`). -/
theorem hand_inner_targets {N : Nat} {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true)
    (σ : DistState) (T : Fin N → Nat) (hdone : ∀ r, 3 ≤ T r → ∀ r', 2 ≤ T r')
    (Q : Fin N → K24PC) (hQ : ∀ r, AtChain N (T r) (Q r)) :
    ∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g ∧
      ∀ r, g.pc (notifyAgent r) = some (.ready (Q r)) := by
  classical
  obtain ⟨xs, g0, run0, hg0⟩ := hand_targets hsym σ T hdone
  have P : ∀ m, ∃ xs g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g ∧
      ∀ r : Fin N, g.pc (notifyAgent r) =
        some (.ready (if r.val < m then Q r else posPC (T r))) := by
    intro m
    induction m with
    | zero => exact ⟨xs, g0, run0, fun r => by simpa using hg0 r⟩
    | succ m ih =>
      obtain ⟨ys, g, run, hg⟩ := ih
      by_cases hmN : m < N
      · rcases hQ ⟨m, hmN⟩ with he | ⟨h0, s, slot, hs, he⟩
        · refine ⟨ys, g, run, fun r => ?_⟩
          rw [hg r]
          by_cases hr : r = ⟨m, hmN⟩
          · subst hr; simp [he]
          · have hv : r.val ≠ m := fun e => hr (Fin.ext e)
            have e : (r.val < m + 1) ↔ (r.val < m) := by omega
            simp only [e]
        · have hpath : Relation.ReflTransGen (HandEdge N vv ⟨m, hmN⟩) (posPC (T ⟨m, hmN⟩))
              (Q ⟨m, hmN⟩) := by
            rw [h0, he]; exact zero_prefix N vv _ _ s slot rfl hs
          have hat : g.pc (notifyAgent ⟨m, hmN⟩) = some (.ready (posPC (T ⟨m, hmN⟩))) := by
            rw [hg]; simp
          obtain ⟨zs, g', run', hat', hoth⟩ := hand_path_run hsym ⟨m, hmN⟩ hpath run hat
            (fun h3 => by rw [he] at h3; simp [chainPos] at h3)
          refine ⟨_, g', Run.trans run run', fun r => ?_⟩
          by_cases hr : r = ⟨m, hmN⟩
          · subst hr; simpa using hat'
          · have hv : r.val ≠ m := fun e => hr (Fin.ext e)
            have e : (r.val < m + 1) ↔ (r.val < m) := by omega
            rw [hoth r hr, hg r]; simp only [e]
      · refine ⟨ys, g, run, fun r => ?_⟩
        have e : (r.val < m + 1) ↔ (r.val < m) := by have := r.isLt; omega
        rw [hg r]; simp only [e]
  obtain ⟨ys, g, run, hg⟩ := P N
  exact ⟨ys, g, run, fun r => by simpa [r.isLt] using hg r⟩

/-- UNSIGNED (round 19). **Rank agents between the two steps of a hand edge, from any reachable
ready state.** If the hand model reaches `g0` with each rank agent ready at `Q r`, and the edge
out of `Q r` is one group with no tail for every agent in `W`, then idle segment steps of the
agents in `W` reach a state `g` with the memory and trace of `g0` in which each agent in `W` waits
at that group and every other agent is still ready at `Q r`. -/
theorem hand_mid_of {N : Nat} {vv : NotifyVariant} {σ : DistState} {xs : Schedule}
    {g0 : Config K24PC}
    (run0 : Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g0)
    (Q : Fin N → K24PC) (hg0 : ∀ r, g0.pc (notifyAgent r) = some (.ready (Q r)))
    (W : Fin N → Bool)
    (hW : ∀ r, W r = Bool.true → ∃ h k, k24Next N vv Bool.false r (Q r) = .emitGroup h [] k) :
    ∃ ys g, Run (repairedK24Launch N vv) g0 ys g ∧ g.mem = g0.mem ∧ g.trace = g0.trace ∧
      ∀ r, (W r = Bool.true → ∃ h k, k24Next N vv Bool.false r (Q r) = .emitGroup h [] k ∧
          g.pc (notifyAgent r) = some (.waiting h [] k)) ∧
        (W r = Bool.false → g.pc (notifyAgent r) = some (.ready (Q r))) := by
  classical
  have sl := k24_singleton N vv Bool.false
  have P : ∀ m, ∃ ys g, Run (repairedK24Launch N vv) g0 ys g ∧ g.mem = g0.mem ∧
      g.trace = g0.trace ∧ ∀ r : Fin N,
        ((r.val < m ∧ W r = Bool.true) → ∃ h k,
          k24Next N vv Bool.false r (Q r) = .emitGroup h [] k ∧
          g.pc (notifyAgent r) = some (.waiting h [] k)) ∧
        (¬ (r.val < m ∧ W r = Bool.true) → g.pc (notifyAgent r) = some (.ready (Q r))) := by
    intro m
    induction m with
    | zero => exact ⟨[], g0, .nil _, rfl, rfl, fun r => ⟨fun h => absurd h.1 (Nat.not_lt_zero _),
        fun _ => hg0 r⟩⟩
    | succ m ih =>
      obtain ⟨ys, g, ry, hm, ht, hg⟩ := ih
      by_cases hw : ∃ hmN : m < N, W ⟨m, hmN⟩ = Bool.true
      · obtain ⟨hmN, hwm⟩ := hw
        have hat : g.pc (notifyAgent ⟨m, hmN⟩) = some (.ready (Q ⟨m, hmN⟩)) :=
          (hg ⟨m, hmN⟩).2 fun h => Nat.lt_irrefl _ h.1
        obtain ⟨h, k, hnx⟩ := hW _ hwm
        have hnx' : ((repairedK24Launch N vv).program (notifyAgent ⟨m, hmN⟩)).next
            (Q ⟨m, hmN⟩) g.mem = .emitGroup h [] k := by
          simpa [k24Launch] using hnx
        have st := sl.step_segment (Run.trans run0 ry) hat
        refine ⟨ys ++ [.agent (notifyAgent ⟨m, hmN⟩)], _, run_append ry (.cons st (.nil _)), ?_,
          ?_, fun r => ?_⟩
        · exact hm
        · rw [← ht]; simp [Machine.trace, Occurrence.event?]
        · by_cases hr : r = ⟨m, hmN⟩
          · subst hr
            exact ⟨fun _ => ⟨h, k, hnx, by simp [hnx', VeriTile.Dist.Next.cursor]⟩,
              fun hn => absurd ⟨Nat.lt_succ_self m, hwm⟩ hn⟩
          · have hne : notifyAgent r ≠ notifyAgent ⟨m, hmN⟩ := fun e => hr (notifyAgent_injective e)
            have hv : r.val ≠ m := fun e => hr (Fin.ext e)
            have e : (r.val < m + 1 ∧ W r = Bool.true) ↔ (r.val < m ∧ W r = Bool.true) := by
              constructor <;> rintro ⟨a, b⟩ <;> exact ⟨by omega, b⟩
            simp only [Function.update_of_ne hne]
            rw [e]; exact hg r
      · refine ⟨ys, g, ry, hm, ht, fun r => ?_⟩
        have e : (r.val < m + 1 ∧ W r = Bool.true) ↔ (r.val < m ∧ W r = Bool.true) := by
          constructor
          · rintro ⟨a, b⟩
            refine ⟨?_, b⟩
            rcases Nat.lt_succ_iff_lt_or_eq.1 a with a | a
            · exact a
            · subst a; exact absurd ⟨r.isLt, by simpa using b⟩ hw
          · rintro ⟨a, b⟩; exact ⟨by omega, b⟩
        rw [e]; exact hg r
  obtain ⟨ys, g, ry, hm, ht, hg⟩ := P N
  exact ⟨ys, g, ry, hm, ht, fun r =>
    ⟨fun hw => (hg r).1 ⟨r.isLt, hw⟩, fun hw => (hg r).2 fun h => by simp [hw] at h⟩⟩

/-- UNSIGNED (round 19). **Every hand state with rank agents at inner `.zeroCtrl` positions, ready
or mid-edge.** `hand_inner_targets` followed by `hand_mid_of`: for every reachable chain
assignment `T`, every choice `Q` of hand positions with `AtChain N (T r) (Q r)` and every set `W`
of ranks at positions `≤ 2`, the hand model reaches `g0` with each agent ready at `Q r`, and from
it a state `g` with the memory and trace of `g0` in which the agents in `W` wait mid-edge. -/
theorem hand_inner_mid_targets {N : Nat} {vv : NotifyVariant} (hsym : vv.symmetric = Bool.true)
    (σ : DistState) (T : Fin N → Nat) (hdone : ∀ r, 3 ≤ T r → ∀ r', 2 ≤ T r')
    (Q : Fin N → K24PC) (hQ : ∀ r, AtChain N (T r) (Q r))
    (W : Fin N → Bool) (hW : ∀ r, W r = Bool.true → T r ≤ 2) :
    ∃ xs g0 ys g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ) xs g0 ∧
      (∀ r, g0.pc (notifyAgent r) = some (.ready (Q r))) ∧
      Run (repairedK24Launch N vv) g0 ys g ∧ g.mem = g0.mem ∧ g.trace = g0.trace ∧
      ∀ r, (W r = Bool.true → ∃ h k, k24Next N vv Bool.false r (Q r) = .emitGroup h [] k ∧
          g.pc (notifyAgent r) = some (.waiting h [] k)) ∧
        (W r = Bool.false → g.pc (notifyAgent r) = some (.ready (Q r))) := by
  obtain ⟨xs, g0, run0, hg0⟩ := hand_inner_targets hsym σ T hdone Q hQ
  obtain ⟨ys, g, ry, hm, ht, hg⟩ :=
    hand_mid_of run0 Q hg0 W fun r hw => atChain_emits N vv r (hW r hw) (hQ r)
  exact ⟨xs, g0, ys, g, run0, hg0, ry, hm, ht, hg⟩

/-- UNSIGNED (round 19). **The converse of the fold for every hand position at a reachable chain
assignment** (under pieces 1 and 2, `K24SignalSymm` and `N ≤ 128`): inner `.zeroCtrl s slot`
positions and mid-edge agents included. For every reachable chain assignment `T`, every `Q` with
`AtChain N (T r) (Q r)` and every set `W` of ranks at positions `≤ 2`, the hand model reaches the
state (`hand_inner_mid_targets`), each `Q r` is at chain position `T r`, and the generated launch
has a run whose fold is `T` (`genK24P_fold_converse3`). The memory of the hand state is not
matched. -/
theorem genK24P_fold_converse_inner (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N : Nat} (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hN128 : N ≤ 128) {σ : DistState} (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ)
    (hsym : K24SignalSymm env) {vv : NotifyVariant} (hvv : vv.symmetric = Bool.true)
    (σ' : DistState) (T : Fin N → Nat) (hT : ∀ r, T r ≤ 3) (hdone : ∀ r, 3 ≤ T r → ∀ r', 2 ≤ T r')
    (Q : Fin N → K24PC) (hQ : ∀ r, AtChain N (T r) (Q r))
    (W : Fin N → Bool) (hW : ∀ r, W r = Bool.true → T r ≤ 2) :
    (∃ xs g0 ys g, Run (repairedK24Launch N vv) ((repairedK24Launch N vv).initial σ') xs g0 ∧
      (∀ r, g0.pc (notifyAgent r) = some (.ready (Q r))) ∧
      Run (repairedK24Launch N vv) g0 ys g ∧ g.mem = g0.mem ∧ g.trace = g0.trace ∧
      ∀ r, (W r = Bool.true → ∃ h k, k24Next N vv Bool.false r (Q r) = .emitGroup h [] k ∧
          g.pc (notifyAgent r) = some (.waiting h [] k)) ∧
        (W r = Bool.false → g.pc (notifyAgent r) = some (.ready (Q r)))) ∧
    (∀ r, chainPos (Q r) = T r) ∧
    ∃ sched f, Run (genK24NLaunch (plan128 v) env σ₀ C N)
        ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f ∧
      ∀ r : Fin N, rankPos N f r.val = T r :=
  ⟨hand_inner_mid_targets hvv σ' T hdone Q hQ W hW, fun r => atChain_pos (hT r) (hQ r),
    (genK24P_fold_converse3 v env hN hσ hcount hN128 h1 h2 hsym hvv σ' T hT hdone).2⟩

/-! ## Round 19: the footprint of the value map `ctrlNat` (UNSIGNED)

`ctrlNat N` keeps `numRanks` and `context`, is the identity on every cell that is no hand control
word, and on a control word changes only a non-negative `int` cell (to the `nat` cell of the same
number). It is injective on memories whose control words hold `int` cells, which every complete
generated run's final memory does (`genK24P_ctrlNat_inj`), so reading through it loses nothing. It
is not injective on arbitrary cells: the `int` and the `nat` zero have the same image
(`natOfIntCell_collide`). -/

/-- UNSIGNED (round 19). `ctrlNat` keeps `numRanks`. -/
theorem ctrlNat_numRanks (N : Nat) (m : DistState) : (ctrlNat N m).numRanks = m.numRanks := rfl

/-- UNSIGNED (round 19). `ctrlNat` keeps `context`. -/
theorem ctrlNat_context (N : Nat) (m : DistState) : (ctrlNat N m).context = m.context := rfl

/-- UNSIGNED (round 19). **The footprint of `ctrlNat`.** A cell that `ctrlNat N` changes is a hand
control word holding a non-negative `int` cell. So `ctrlNat` is the identity on every non-control
cell (`ctrlNat_off`) and on every control word that holds no non-negative `int`. -/
theorem ctrlNat_footprint {N : Nat} {m : DistState} {p : Addr}
    (h : (ctrlNat N m).cell p ≠ m.cell p) :
    IsChannelCtrlAddr N p ∧ ∃ z : Int, 0 ≤ z ∧ m.cell p = ⟨.int, z⟩ := by
  by_cases hp : IsChannelCtrlAddr N p
  · refine ⟨hp, ?_⟩
    rw [ctrlNat_on hp] at h
    generalize m.cell p = c at h ⊢
    obtain ⟨t, z⟩ := c
    cases t <;> simp only [natOfIntCell, ne_eq, not_true_eq_false] at h
    by_cases hz : (0 : Int) ≤ z
    · exact ⟨z, hz, rfl⟩
    · simp [hz] at h
  · exact absurd (ctrlNat_off hp) h

/-- UNSIGNED (round 19). The value map is injective on `int` cells. -/
theorem natOfIntCell_inj_int {c c' : VeriTile.Triton.MemCell} (hc : c.1 = .int)
    (hc' : c'.1 = .int) (h : natOfIntCell c = natOfIntCell c') : c = c' := by
  obtain ⟨t, z⟩ := c
  obtain ⟨t', z'⟩ := c'
  simp only at hc hc'
  subst hc hc'
  have e : ∀ (a b : Int), (⟨.nat, a.toNat⟩ : VeriTile.Triton.MemCell) ≠ ⟨.int, b⟩ :=
    fun _ _ h => by have := congrArg Sigma.fst h; simp at this
  by_cases hz : (0 : Int) ≤ z <;> by_cases hz' : (0 : Int) ≤ z' <;>
    simp only [natOfIntCell, hz, hz', if_true, if_false, VeriTile.Triton.MemCell.of] at h
  · have h2 : z.toNat = z'.toNat := by simpa using h
    have ha : ((z.toNat : Nat) : Int) = z := Int.toNat_of_nonneg hz
    have hb : ((z'.toNat : Nat) : Int) = z' := Int.toNat_of_nonneg hz'
    have : z = z' := by rw [← ha, ← hb, h2]
    rw [this]
  · exact absurd h (e _ _)
  · exact absurd h.symm (e _ _)
  · exact h

/-- UNSIGNED (round 19). Off `int` cells the value map is not injective: the `int` zero and the
`nat` zero have the same image. -/
theorem natOfIntCell_collide :
    natOfIntCell (.of .int (0 : Int)) = natOfIntCell (.of .nat 0) ∧
      (VeriTile.Triton.MemCell.of .int (0 : Int)) ≠ .of .nat 0 := by
  refine ⟨by simp [natOfIntCell, VeriTile.Triton.MemCell.of], fun h => ?_⟩
  have := congrArg Sigma.fst h
  simp [VeriTile.Triton.MemCell.of] at this

/-- UNSIGNED (round 19). **`ctrlNat` is injective on memories whose control words hold `int`
cells.** -/
theorem ctrlNat_inj {N : Nat} {m m' : DistState}
    (hint : ∀ p, IsChannelCtrlAddr N p → (m.cell p).1 = .int ∧ (m'.cell p).1 = .int)
    (h : ctrlNat N m = ctrlNat N m') : m = m' := by
  have hn : (ctrlNat N m).numRanks = (ctrlNat N m').numRanks := congrArg DistState.numRanks h
  have hx : (ctrlNat N m).context = (ctrlNat N m').context := congrArg DistState.context h
  rw [ctrlNat_numRanks, ctrlNat_numRanks] at hn
  rw [ctrlNat_context, ctrlNat_context] at hx
  have hcell : m.cell = m'.cell := funext fun p => by
    have e := congrFun (congrArg DistState.cell h) p
    by_cases hp : IsChannelCtrlAddr N p
    · rw [ctrlNat_on hp, ctrlNat_on hp] at e
      exact natOfIntCell_inj_int (hint p hp).1 (hint p hp).2 e
    · rwa [ctrlNat_off hp, ctrlNat_off hp] at e
  obtain ⟨a, b, c⟩ := m
  obtain ⟨a', b', c'⟩ := m'
  simp only at hn hx hcell
  subst hn hx hcell
  rfl

/-- UNSIGNED (round 19). The generated zero is an `int` cell. -/
theorem zeroCell_int (C N r : Nat) (region : String) : (zeroCell C N r region).1 = .int := rfl

/-- UNSIGNED (round 19). **Reading through `ctrlNat` loses nothing on generated final memories**
(for `0 < C`): two complete runs of the generated launch whose final memories agree through
`ctrlNat` have the same final memory. -/
theorem genK24P_ctrlNat_inj (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hC : 0 < C)
    {σ τ : DistState} {sched sched' : Schedule} {f f' : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) (hc : Complete f)
    (run' : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial τ) sched' f') (hc' : Complete f')
    (h : ctrlNat N f.mem = ctrlNat N f'.mem) : f.mem = f'.mem := by
  refine ctrlNat_inj (fun p hp => ?_) h
  obtain ⟨s, d, slot, rfl⟩ := hp
  rw [(genK24P_post v env hN hσ hcount hC run hc).1 s d slot,
    (genK24P_post v env hN hσ hcount hC run' hc').1 s d slot]
  exact ⟨rfl, rfl⟩

/-! ## Round 19: the postcondition without the value map (UNSIGNED), and its candidate
`ImplementsAll` (CANDIDATE, owner option (d))

The hand frame read through `ctrlNat` says the same as a statement that does not mention the map:
some memory that meets the hand frame agrees with the generated memory in `numRanks`, `context`
and every cell other than the hand control words, and each hand control word of the generated
memory holds the int32 zero. -/

/-- UNSIGNED (round 19). **The postcondition without the value map, for every `0 < C`.** Every
complete run of the generated launch from `σ` ends in a memory `f.mem` for which some memory `m`
meets the unsigned hand-model `AfterNotifyCachedDispatchFrame N σ m`, agrees with `f.mem` in `numRanks`,
`context` and every cell that is no hand control word, and every hand control word of `f.mem`
holds the int32 zero `zeroCell`. -/
theorem genK24P_post_upToZero (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hC : 0 < C)
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) (hc : Complete f) :
    ∃ m, AfterNotifyCachedDispatchFrame N σ m ∧ m.numRanks = f.mem.numRanks ∧
      m.context = f.mem.context ∧ (∀ p, ¬ IsChannelCtrlAddr N p → m.cell p = f.mem.cell p) ∧
      ∀ s d : Fin N, ∀ slot : Fin 4,
        f.mem.cell (ctrlAddr s.val d.val slot) = zeroCell C N d.val "channel_start_offset" :=
  ⟨ctrlNat N f.mem, genK24P_post_mapped v env hN hσ hcount hC hw hnum run hc, rfl, rfl,
    fun _ hp => ctrlNat_off hp, (genK24P_post v env hN hσ hcount hC run hc).1⟩

/-- UNSIGNED (round 19). `genK24P_post_upToZero` for the wrapper. -/
theorem k24Wrap_post_upToZero (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hC : 0 < C)
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N) {sched : Schedule}
    {f : Config (K24RPC v env σ₀ C N)}
    (run : Run (k24WrapLaunch v env σ₀ C N) ((k24WrapLaunch v env σ₀ C N).initial σ) sched f)
    (hc : Complete f) :
    ∃ m, AfterNotifyCachedDispatchFrame N σ m ∧ m.numRanks = f.mem.numRanks ∧
      m.context = f.mem.context ∧ (∀ p, ¬ IsChannelCtrlAddr N p → m.cell p = f.mem.cell p) ∧
      ∀ s d : Fin N, ∀ slot : Fin 4,
        f.mem.cell (ctrlAddr s.val d.val slot) = zeroCell C N d.val "channel_start_offset" := by
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim (k24Wrap_initial_rel v env σ₀ C N σ) run
  have hm : f.mem = f'.mem := congrArg Machine.mem hR.1
  rw [hm]
  exact genK24P_post_upToZero v env hN hσ hcount hC hw hnum run' (k24Wrap_complete hR hc)

/-- CANDIDATE, PENDING THE OWNER'S CHOICE (owner option (d)); NOT A LEDGER CLAIM. **`ImplementsAll`
for the wrapper with a postcondition that does not mention `ctrlNat`**, for every `0 < C`: the
postcondition of `genK24P_post_upToZero`. Its premises and its `Safe` part are those of
`k24Wrap_implementsAll_candidate`. Of the three pending choices it depends on option (d) (the
launch is the wrapper) and on the wrapper's `footprints`/`groups` at unreachable cursors, but not
on `ctrlNat`. -/
theorem k24Wrap_implementsAll_upToZero_candidate (v : Nat) (env : Dist.Launch Unit)
    {σ₀ : DistState} {C N : Nat} (hN : N < int32Limit) (hσ : σ₀.numRanks = N)
    (hcount : 128 * N < 2 ^ 31) (hN128 : N ≤ 128) (hC : 0 < C) (hg : K24GridRank env N)
    (hro : K24Roster N (genK24NLaunch (plan128 v) env σ₀ C N))
    (hinit : K24CounterInit (genK24NLaunch (plan128 v) env σ₀ C N))
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N)
    (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ) (hsym : K24SignalSymm env) :
    ImplementsAll (k24WrapLaunch v env σ₀ C N) σ (fun f =>
      ∃ m, AfterNotifyCachedDispatchFrame N σ m ∧ m.numRanks = f.mem.numRanks ∧
        m.context = f.mem.context ∧ (∀ p, ¬ IsChannelCtrlAddr N p → m.cell p = f.mem.cell p) ∧
        ∀ s d : Fin N, ∀ slot : Fin 4,
          f.mem.cell (ctrlAddr s.val d.val slot) = zeroCell C N d.val "channel_start_offset") :=
  ⟨(k24Wrap_implementsAll_candidate v env hN hσ hcount hN128 hC hg hro hinit hw hnum h1 h2
      hsym).1,
    fun _ _ run hc => k24Wrap_post_upToZero v env hN hσ hcount hC hw hnum run hc⟩

#axiomsClean atChain_pos
#axiomsClean atChain_emits
#axiomsClean zero_prefix
#axiomsClean hand_inner_targets
#axiomsClean hand_mid_of
#axiomsClean hand_inner_mid_targets
#axiomsClean genK24P_fold_converse_inner
#axiomsClean ctrlNat_numRanks
#axiomsClean ctrlNat_context
#axiomsClean ctrlNat_footprint
#axiomsClean natOfIntCell_inj_int
#axiomsClean natOfIntCell_collide
#axiomsClean ctrlNat_inj
#axiomsClean zeroCell_int
#axiomsClean genK24P_ctrlNat_inj
#axiomsClean genK24P_post_upToZero
#axiomsClean k24Wrap_post_upToZero
#axiomsClean k24Wrap_implementsAll_upToZero_candidate

#print axioms atChain_pos
#print axioms atChain_emits
#print axioms zero_prefix
#print axioms hand_inner_targets
#print axioms hand_mid_of
#print axioms hand_inner_mid_targets
#print axioms genK24P_fold_converse_inner
#print axioms ctrlNat_numRanks
#print axioms ctrlNat_context
#print axioms ctrlNat_footprint
#print axioms natOfIntCell_inj_int
#print axioms natOfIntCell_collide
#print axioms ctrlNat_inj
#print axioms zeroCell_int
#print axioms genK24P_ctrlNat_inj
#print axioms genK24P_post_upToZero
#print axioms k24Wrap_post_upToZero
#print axioms k24Wrap_implementsAll_upToZero_candidate

/-! ## Round 20: the K24 sign-package candidate (owner list 81 items 12–14)

UNSIGNED, a sign-package candidate, not a ledger claim. The owner chose option (d) (item 14): the
claim is proved for the wrapper launch `k24WrapLaunch`, and `k24Gen_to_wrap_sim` maps every run
of the generated launch to a wrapper run. The hand frame is read through the definition
`ctrlNat` (item 13). The environment premises `K24SignalSymm`, `K24GridRank`, `K24Roster` and
`NumRanksCells` are named premises (item 12, option (a)); `K24CounterInit`, `K24WordInitCounting`
and `K24WordInitBound` are the named premises of DL-167. No signed statement or frozen definition
changes. -/

section Round20

/-- UNSIGNED (round 20). **The extra cleared cells of `1 < C`**: on every rank `r < N`, cell
`[c, s]` of each of the four control tensors with `0 < c < C` and `s < N` (offset `c * N + s`)
holds the int32 zero `zeroCell`. These cells are no hand control word (`genK24P_extra_cell`), so
`ctrlNat` leaves them as they are and `AfterNotifyCachedDispatchFrame` says nothing about them. -/
def K24ExtraCleared (C N : Nat) (m : DistState) : Prop :=
  ∀ r c s : Nat, r < N → 0 < c → c < C → s < N → ∀ slot : Fin 4,
    m.cell ⟨.global r, ⟨slotRegion slot⟩, c * N + s⟩ = zeroCell C N r "channel_start_offset"

/-- UNSIGNED (round 20). Every complete run of the generated launch ends with the extra cleared
cells at the int32 zero: each such cell is in the cleared share of thread
`(c * N + s) / v % 128` of its rank (`genK24P_mem_clearShare`), and `genK24P_post` zeroes every
cleared share. -/
theorem genK24P_extraCleared (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hC : 0 < C)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f) (hc : Complete f) :
    K24ExtraCleared C N f.mem := by
  intro r c s hr _ hcC hs slot
  refine (genK24P_post v env hN hσ hcount hC run hc).2.1 r ((c * N + s) / v % 128) _ hr
    (Nat.mod_lt _ (by decide)) ⟨slotRegion slot, ?_, ?_⟩
  · fin_cases slot <;> simp [slotRegion, ctrlRegions]
  · rw [genK24P_mem_clearShare]
    exact ⟨c, hcC, s, hs, rfl, genK24P_ctrl_addrAt C N r c s slot⟩

/-- UNSIGNED (round 20). **The simulation from generated runs to wrapper runs** (owner list 81
item 14). Every run of the generated launch from the initial configuration of `σ` is matched by a
run of the wrapper launch from its initial configuration of `σ`, with the same schedule and the
same final memory, history and pending transfers; the wrapper run is complete when the generated
run is. The other direction is `k24Wrap_run_sim`. Since round 23 the runs are those of the
nested-walk launch `genK24NLaunch`; `k24GenU_to_wrap_sim` starts from the generated launch. -/
theorem k24Gen_to_wrap_sim (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat)
    {σ : DistState} {sched : Schedule} {f' : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f') :
    ∃ f, Run (k24WrapLaunch v env σ₀ C N) ((k24WrapLaunch v env σ₀ C N).initial σ) sched f ∧
      f.toMachine = f'.toMachine ∧ (Complete f' → Complete f) := by
  obtain ⟨f, r, hR⟩ := k24Wrap_run_rev_initial v env σ₀ C N run
  exact ⟨f, r, hR.1, k24Wrap_complete_rev hR⟩

/-- SIGNED: data row 478 of `documents/dist/FrozenStatements.tsv` (owner list 87 item 3,
2026-12-29; package round 29, owner list 81 items 12–14).
**The K24 claim, for the wrapper launch, read through `ctrlNat`.** For every vector width `v`,
environment `env`, channel count `0 < C` and rank count `N ≤ 128` (with the int32 bounds of the
launch shape), under the four named environment premises (`K24SignalSymm`, `K24GridRank`,
`K24Roster`, `NumRanksCells`) and the DL-167 premises (`K24CounterInit` on the launch,
`K24WordInitCounting` and `K24WordInitBound` on the start state `σ` with `σ.numRanks = N`):
- `ImplementsAll`: the wrapper launch is `Safe` (`SoundLaunch`, `DRF`, no `Fault`), and every
  complete run ends in a memory that, read through `ctrlNat` on the hand control words, meets the
  unsigned hand-model `AfterNotifyCachedDispatchFrame N σ`, and whose extra cleared cells of `1 < C`
  (`K24ExtraCleared`) hold the int32 zero;
- `Completes`: some run is complete and race-free.
Generated runs map to wrapper runs by `k24GenU_to_wrap_sim` (round 24: with no obligation left,
`K24NoLoopReach` is proved by `genK24N_noLoopReach`; `k24Gen_to_wrap_sim` from the nested-walk
launch `genK24NLaunch`).
Round 23 (owner list 84 item 3, option (a)): this is the claim proposed for signing; its K26 bridge
on the `ctrlNat` image is `k24Wrap_k26_on_ctrlNat`. -/
theorem k24_wrap_claim (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hN128 : N ≤ 128) (hC : 0 < C)
    (hsym : K24SignalSymm env) (hg : K24GridRank env N)
    (hro : K24Roster N (genK24PLaunch (plan128 v) env σ₀ C N))
    (hw : NumRanksCells env.cells)
    (hinit : K24CounterInit (genK24PLaunch (plan128 v) env σ₀ C N))
    {σ : DistState} (hnum : σ.numRanks = N)
    (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ) :
    ImplementsAll (k24WrapLaunch v env σ₀ C N) σ
      (fun f => AfterNotifyCachedDispatchFrame N σ (ctrlNat N f.mem) ∧
        K24ExtraCleared C N f.mem) ∧
    Completes (k24WrapLaunch v env σ₀ C N) σ := by
  refine ⟨⟨(k24Wrap_implementsAll_candidate v env hN hσ hcount hN128 hC hg hro hinit hw hnum
      h1 h2 hsym).1, fun _ _ run hc => ⟨k24Wrap_post_mapped v env hN hσ hcount hC hw hnum run hc,
      ?_⟩⟩, k24Wrap_completes v env hN hσ hcount hN128 h1 h2 hsym⟩
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim (k24Wrap_initial_rel v env σ₀ C N σ) run
  rw [show _ = f'.mem from congrArg Machine.mem hR.1]
  exact genK24P_extraCleared v env hN hσ hcount hC run' (k24Wrap_complete hR hc)

end Round20

#axiomsClean genK24P_extraCleared
#axiomsClean k24Gen_to_wrap_sim
#axiomsClean k24_wrap_claim

#print axioms genK24P_extraCleared
#print axioms k24Gen_to_wrap_sim
#print axioms k24_wrap_claim

/-! ## Round 20: a stronger companion of `k24_wrap_claim` without the value map (UNSIGNED)

Vacuity review 8056356864 item 1: the up-to-zero postcondition states the final memory directly
(the hand frame off the control words, and the int32 zero on every hand control word), so it is
stronger than the reading through `ctrlNat`. The claim stays `k24_wrap_claim` (owner list 81
item 13); this companion is for the owner's comparison. -/

section Round20Companion

/-- UNSIGNED (round 20). `zeroCell` does not depend on its region argument: all four control
tensors have dtype `int`, so `zeroCell C N r "channel_start_offset"` is the int32 zero of every
slot. -/
theorem zeroCell_region (C N r : Nat) (a b : String) : zeroCell C N r a = zeroCell C N r b := rfl

/-- UNSIGNED (round 20), COMPANION OF `k24_wrap_claim` (same premises, not a ledger claim). Under
the owner's option (a) (owner list 84 item 3) it stays a supporting lemma and is not proposed
for signing.
`ImplementsAll` for the wrapper with the up-to-zero postcondition of `k24Wrap_post_upToZero` in
place of the reading through `ctrlNat`: the final memory agrees with some memory meeting the
unsigned hand-model `AfterNotifyCachedDispatchFrame N σ` in `numRanks`, in `context` and off the hand control
words, and every hand control word holds the int32 zero; plus `K24ExtraCleared` and
`Completes`. -/
theorem k24_wrap_claim_upToZero (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hN128 : N ≤ 128) (hC : 0 < C)
    (hsym : K24SignalSymm env) (hg : K24GridRank env N)
    (hro : K24Roster N (genK24PLaunch (plan128 v) env σ₀ C N))
    (hw : NumRanksCells env.cells)
    (hinit : K24CounterInit (genK24PLaunch (plan128 v) env σ₀ C N))
    {σ : DistState} (hnum : σ.numRanks = N)
    (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ) :
    ImplementsAll (k24WrapLaunch v env σ₀ C N) σ (fun f =>
      (∃ m, AfterNotifyCachedDispatchFrame N σ m ∧ m.numRanks = f.mem.numRanks ∧
        m.context = f.mem.context ∧ (∀ p, ¬ IsChannelCtrlAddr N p → m.cell p = f.mem.cell p) ∧
        ∀ s d : Fin N, ∀ slot : Fin 4,
          f.mem.cell (ctrlAddr s.val d.val slot) = zeroCell C N d.val "channel_start_offset") ∧
      K24ExtraCleared C N f.mem) ∧
    Completes (k24WrapLaunch v env σ₀ C N) σ := by
  have h := k24_wrap_claim v env hN hσ hcount hN128 hC hsym hg hro hw hinit hnum h1 h2
  exact ⟨⟨h.1.1, fun _ _ run hc =>
    ⟨k24Wrap_post_upToZero v env hN hσ hcount hC hw hnum run hc, (h.1.2 _ _ run hc).2⟩⟩, h.2⟩

end Round20Companion

#axiomsClean zeroCell_region
#axiomsClean k24_wrap_claim_upToZero

#print axioms zeroCell_region
#print axioms k24_wrap_claim_upToZero

/-! ## Round 20: a closed instance of every premise of `k24_wrap_claim` (UNSIGNED) -/

section Round20Witness

/-- UNSIGNED (round 20). The witness roster: every rendezvous counter lists the `128 N` generated
threads (thread `i % 128` of rank `i / 128`), and every block phase object of a CTA on rank `r`
lists the 128 threads of rank `r`. -/
def k24WitnessRoster (N : Nat) : Counter → Option (List Agent)
  | .rendezvous _ => some ((List.range (128 * N)).map fun i => genAgent (i / 128) (i % 128))
  | .phase c _ => some ((List.range 128).map (genAgent c.rank))
  | _ => none

/-- UNSIGNED (round 20). The witness environment: every region symmetric, one grid dimension on
every rank, every abstract counter starting at `0`, the witness roster and the hand cell writes
`notifyCellWrites`; it runs no program of its own. -/
def k24WitnessEnv (N : Nat) : Dist.Launch Unit where
  program a := ⟨fun _ => noRunSeg a, fun _ _ => .finish⟩
  start _ := none
  symm _ := Bool.true
  reach := (repairedK24Launch N repairedNotifyVariant).reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster := k24WitnessRoster N
  cells := notifyCellWrites

/-- UNSIGNED (round 20). The witness environment meets `K24Roster` and `K24CounterInit` for the
generated launch, for every `v`, `σ₀`, `C` and `N`. -/
theorem k24WitnessEnv_roster (v : Nat) (σ₀ : DistState) (C N : Nat) :
    K24Roster N (genK24NLaunch (plan128 v) (k24WitnessEnv N) σ₀ C N) ∧
    K24CounterInit (genK24NLaunch (plan128 v) (k24WitnessEnv N) σ₀ C N) := by
  refine ⟨⟨⟨_, rfl, ?_, by simp, fun r tx hr htx => ?_⟩, fun r _ => ⟨_, rfl, ?_, by simp, rfl,
    fun tx htx => List.mem_map.2 ⟨tx, List.mem_range.2 htx, rfl⟩⟩⟩, rfl⟩
  · refine List.Nodup.map_on (fun i _ j _ h => ?_) List.nodup_range
    obtain ⟨h1, h2⟩ := genAgent_inj h
    omega
  · exact List.mem_map.2 ⟨128 * r + tx, List.mem_range.2 (by omega), by
      rw [show (128 * r + tx) / 128 = r by omega, show (128 * r + tx) % 128 = tx by omega]⟩
  · exact List.Nodup.map (fun _ _ h => (genAgent_inj h).2) List.nodup_range

/-- UNSIGNED (round 20). **Every premise of `k24_wrap_claim` holds at a closed instance**: two
ranks, two channels (so the extra cleared cells exist), vector width 1, the witness environment
and the all-zero `nat` state `mkNotifyState 2`, and so the claim's conclusion holds there. -/
theorem k24_wrap_claim_witness :
    ImplementsAll (k24WrapLaunch 1 (k24WitnessEnv 2) (mkNotifyState 2) 2 2) (mkNotifyState 2)
      (fun f => AfterNotifyCachedDispatchFrame 2 (mkNotifyState 2) (ctrlNat 2 f.mem) ∧
        K24ExtraCleared 2 2 f.mem) ∧
    Completes (k24WrapLaunch 1 (k24WitnessEnv 2) (mkNotifyState 2) 2 2) (mkNotifyState 2) :=
  k24_wrap_claim 1 (k24WitnessEnv 2) (by decide) rfl (by decide) (by decide) (by decide) rfl
    (fun _ _ => rfl) (k24WitnessEnv_roster 1 (mkNotifyState 2) 2 2).1 numRanksCells_notify
    (k24WitnessEnv_roster 1 (mkNotifyState 2) 2 2).2 rfl (fun _ _ _ _ => ⟨0, rfl⟩)
    (fun _ _ n _ _ h => by
      have h3 : (some 0 : Option Nat) = some n :=
        congrArg (fun c : VeriTile.Triton.MemCell => c.readAs .nat) h
      have := Option.some.inj h3
      omega)

end Round20Witness

#axiomsClean k24WitnessEnv_roster
#axiomsClean k24_wrap_claim_witness

#print axioms k24WitnessEnv_roster
#print axioms k24_wrap_claim_witness

/-! ## Round 21: a dirty closed instance of `k24_wrap_claim` (UNSIGNED)

The pre-review witness `w20`: three ranks, three channels, vector width 4, a start memory `σ`
different from `σ₀` with dirty control words and `barrier_signal` words at the top of the allowed
range, and an environment that is symmetric only on `barrier_signal` and has grid 1 only on the
three ranks. The start memory fails both conjuncts of the postcondition, a complete run reaches
it, and the final memory differs from the start memory. -/

section Round21Witness

/-- UNSIGNED (round 21). The dirty start cells: `barrier_signal` word `t` holds `2^32 - 2 - t`,
`channel_tail_idx` holds int 42, `channel_head_idx` holds nat 7, `rank_prefix_matrix` holds
`offset + 3`, `recv_topk_idx` holds int `-5`, every other cell nat 0. -/
def k24W20Cell (p : Addr) : VeriTile.Triton.MemCell :=
  if p.region = ⟨"barrier_signal"⟩ then .of .nat (2 ^ 32 - 2 - p.offset)
  else if p.region = ⟨"channel_tail_idx"⟩ then .of .int ((42 : Nat) : Int)
  else if p.region = ⟨"channel_head_idx"⟩ then .of .nat 7
  else if p.region = ⟨"rank_prefix_matrix"⟩ then .of .nat (p.offset + 3)
  else if p.region = ⟨"recv_topk_idx"⟩ then .of .int (-5)
  else .of .nat 0

/-- UNSIGNED (round 21). The dirty start state, three ranks. -/
def k24W20State : DistState := mkNotifyState 3 k24W20Cell

/-- UNSIGNED (round 21). The witness environment with only `barrier_signal` symmetric and grid 1
only on ranks `< 3` (grid 7 elsewhere). -/
def k24W20Env : Dist.Launch Unit :=
  { k24WitnessEnv 3 with
    symm := fun x => decide (x = ⟨"barrier_signal"⟩)
    gridRank := fun r => if r < 3 then 1 else 7 }

theorem k24W20Env_roster (v : Nat) (σ₀ : DistState) (C : Nat) :
    K24Roster 3 (genK24NLaunch (plan128 v) k24W20Env σ₀ C 3) ∧
    K24CounterInit (genK24NLaunch (plan128 v) k24W20Env σ₀ C 3) :=
  k24WitnessEnv_roster v σ₀ C 3

theorem k24W20State_bs (r t : Nat) :
    k24W20State.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (2 ^ 32 - 2 - t) := by
  simp [k24W20State, mkNotifyState, k24W20Cell]

/-- UNSIGNED (round 21). **Every premise of `k24_wrap_claim` holds at the dirty instance** `N = 3`,
`C = 3`, `v = 4`, `σ₀ = mkNotifyState 3 ≠ σ = k24W20State`, and so the claim's conclusion holds. -/
theorem k24_wrap_claim_witness_w20 :
    ImplementsAll (k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3) k24W20State
      (fun f => AfterNotifyCachedDispatchFrame 3 k24W20State (ctrlNat 3 f.mem) ∧
        K24ExtraCleared 3 3 f.mem) ∧
    Completes (k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3) k24W20State :=
  k24_wrap_claim 4 k24W20Env (by decide) rfl (by decide) (by decide) (by decide)
    (by simp [K24SignalSymm, k24W20Env])
    (fun r hr => by simp [k24W20Env, show r < 3 from hr]) (k24W20Env_roster 4 (mkNotifyState 3) 3).1
    numRanksCells_notify (k24W20Env_roster 4 (mkNotifyState 3) 3).2 rfl
    (fun r t _ _ => ⟨2 ^ 32 - 2 - t, k24W20State_bs r t⟩)
    (fun r t n _ _ h => by
      rw [k24W20State_bs] at h
      have h3 : (some (2 ^ 32 - 2 - t) : Option Nat) = some n :=
        congrArg (fun c : VeriTile.Triton.MemCell => c.readAs .nat) h
      have := Option.some.inj h3
      omega)

/-- UNSIGNED (round 21). The start memory fails the `ctrlNat`-read frame (int 42 in a tail word). -/
theorem k24W20_start_not_post :
    ¬ AfterNotifyCachedDispatchFrame 3 k24W20State (ctrlNat 3 k24W20State) := by
  intro h
  have h0 := (h.2.1 ⟨0, by decide⟩ ⟨0, by decide⟩).2.2.2
  have hp : IsChannelCtrlAddr 3 (tailAddr 0 0) := ⟨⟨0, by decide⟩, ⟨0, by decide⟩, ⟨3, by decide⟩, rfl⟩
  rw [ctrlNat_on hp] at h0
  have hc : k24W20State.cell (tailAddr 0 0) = .of .int ((42 : Nat) : Int) := by
    simp [k24W20State, mkNotifyState, k24W20Cell, tailAddr]
  rw [hc, natOfIntCell_ofNat] at h0
  have h4 : (some 42 : Option Nat) = some 0 :=
    congrArg (fun c : VeriTile.Triton.MemCell => c.readAs .nat) h0
  exact absurd (Option.some.inj h4) (by decide)

/-- UNSIGNED (round 21). The start memory fails `K24ExtraCleared`. -/
theorem k24W20_start_not_extra : ¬ K24ExtraCleared 3 3 k24W20State := by
  intro h
  have h1 := h 0 1 0 (by decide) (by decide) (by decide) (by decide) ⟨0, by decide⟩
  have hc : k24W20State.cell ⟨.global 0, ⟨slotRegion ⟨0, by decide⟩⟩, 1 * 3 + 0⟩ = .of .nat 0 := by
    simp [k24W20State, mkNotifyState, k24W20Cell, slotRegion]
  rw [hc] at h1
  exact (zeroCell_ne_nat0 3 3 0 "channel_start_offset").1 h1.symm

/-- UNSIGNED (round 21). A complete run from the dirty start exists and meets both conjuncts. -/
theorem k24W20_reached : ∃ sched f, Run (k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3)
    ((k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3).initial k24W20State) sched f ∧ Complete f ∧
    AfterNotifyCachedDispatchFrame 3 k24W20State (ctrlNat 3 f.mem) ∧ K24ExtraCleared 3 3 f.mem := by
  obtain ⟨sched, f, run, hc, -⟩ := k24_wrap_claim_witness_w20.2
  exact ⟨sched, f, run, hc, k24_wrap_claim_witness_w20.1.2 sched f run hc⟩

/-- UNSIGNED (round 21). **Start ≠ final**: on that run the final memory differs from the start
memory at the extra cell `[1, 0]` of `channel_start_offset` on rank 0. -/
theorem k24W20_moves : ∃ sched f, Run (k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3)
    ((k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3).initial k24W20State) sched f ∧ Complete f ∧
    f.mem.cell ⟨.global 0, ⟨slotRegion ⟨0, by decide⟩⟩, 1 * 3 + 0⟩ ≠
      k24W20State.cell ⟨.global 0, ⟨slotRegion ⟨0, by decide⟩⟩, 1 * 3 + 0⟩ := by
  obtain ⟨sched, f, run, hc, -, hx⟩ := k24W20_reached
  refine ⟨sched, f, run, hc, fun he => ?_⟩
  have h1 := hx 0 1 0 (by decide) (by decide) (by decide) (by decide) ⟨0, by decide⟩
  have hc' : k24W20State.cell ⟨.global 0, ⟨slotRegion ⟨0, by decide⟩⟩, 1 * 3 + 0⟩ = .of .nat 0 := by
    simp [k24W20State, mkNotifyState, k24W20Cell, slotRegion]
  rw [he, hc'] at h1
  exact (zeroCell_ne_nat0 3 3 0 "channel_start_offset").1 h1.symm

/-- UNSIGNED (round 21). Row 463's cached after-notify state from the frame: the frame together
with `CachedDispatchMetadata` on `σ` gives `AfterNotifyCachedDispatchState` for the memory that
meets the frame. For `k24_wrap_claim` that memory is `ctrlNat N f.mem`, not `f.mem`. -/
theorem k24_cachedState_of_frame {N T K : Nat} {R : MoERouting N T}
    {ci : ∀ s d : Fin N, ∀ k, k < count R s d → Fin K → Int}
    {cw : ∀ s d : Fin N, ∀ k, k < count R s d → Fin K → ℝ} {σ m : DistState}
    (hc : CachedDispatchMetadata N T K R ci cw σ) (hf : AfterNotifyCachedDispatchFrame N σ m) :
    AfterNotifyCachedDispatchState N T K R ci cw m :=
  ⟨hf.1, hf.2.1, fun s d => (hf.2.2.1 s d).trans (hc.1 s d),
    fun s d k hk j => (hf.2.2.2.1 d _ _).trans (hc.2.1 s d k hk j),
    fun s d k hk j => (hf.2.2.2.2 d _ _).trans (hc.2.2 s d k hk j)⟩

end Round21Witness

#axiomsClean k24W20Env_roster
#axiomsClean k24W20State_bs
#axiomsClean k24_wrap_claim_witness_w20
#axiomsClean k24W20_start_not_post
#axiomsClean k24W20_start_not_extra
#axiomsClean k24W20_reached
#axiomsClean k24W20_moves
#axiomsClean k24_cachedState_of_frame

#print axioms k24_wrap_claim_witness_w20
#print axioms k24W20_start_not_post
#print axioms k24W20_start_not_extra
#print axioms k24W20_reached
#print axioms k24W20_moves
#print axioms k24_cachedState_of_frame

/-! ## Round 22: the up-to-zero companion against the `ctrlNat` reading (UNSIGNED)

Prep for the owner's choice between `k24_wrap_claim` and `k24_wrap_claim_upToZero`: the
companion's postcondition implies the `ctrlNat` reading (`upToZero_ctrlNat`, lifted to the claims
by `k24_wrap_claim_upToZero_implies`), the converse fails (`k24_upToZero_strict`), and on the raw
final memory the companion's control words refute `#2613`'s K26 `RingChannelZero` premise
(`k24_upToZero_not_k26ChannelZero`). -/

section Round22

/-- UNSIGNED (round 22). **The up-to-zero postcondition implies the `ctrlNat` reading.** If some
memory `m` meets the hand frame and agrees with `fm` in `numRanks` and off the hand control
words, and every hand control word of `fm` is the int32 zero, then `ctrlNat N fm` meets the hand
frame. -/
theorem upToZero_ctrlNat {C N : Nat} {σ fm : DistState}
    (h : ∃ m, AfterNotifyCachedDispatchFrame N σ m ∧ m.numRanks = fm.numRanks ∧
      m.context = fm.context ∧ (∀ p, ¬ IsChannelCtrlAddr N p → m.cell p = fm.cell p) ∧
      ∀ s d : Fin N, ∀ slot : Fin 4,
        fm.cell (ctrlAddr s.val d.val slot) = zeroCell C N d.val "channel_start_offset") :
    AfterNotifyCachedDispatchFrame N σ (ctrlNat N fm) := by
  obtain ⟨m, hf, hn, -, hoff, hz⟩ := h
  have hcell : ∀ p, (ctrlNat N fm).cell p = m.cell p := by
    intro p
    by_cases hp : IsChannelCtrlAddr N p
    · obtain ⟨s, d, slot, rfl⟩ := hp
      rw [ctrlNat_on ⟨s, d, slot, rfl⟩, hz s d slot, natOfIntCell_zeroCell]
      have h0 := hf.2.1 s d
      fin_cases slot
      exacts [h0.1.symm, h0.2.1.symm, h0.2.2.1.symm, h0.2.2.2.symm]
    · rw [ctrlNat_off hp, hoff p hp]
  refine ⟨by rw [ctrlNat_numRanks, ← hn]; exact hf.1, ?_, fun s d => (hcell _).trans (hf.2.2.1 s d),
    fun d row j => (hcell _).trans (hf.2.2.2.1 d row j),
    fun d row j => (hcell _).trans (hf.2.2.2.2 d row j)⟩
  intro s d
  exact ⟨(hcell _).trans (hf.2.1 s d).1, (hcell _).trans (hf.2.1 s d).2.1,
    (hcell _).trans (hf.2.1 s d).2.2.1, (hcell _).trans (hf.2.1 s d).2.2.2⟩

/-- UNSIGNED (round 22). **`k24_wrap_claim_upToZero` implies `k24_wrap_claim`'s conclusion**, for
the same launch and start state: the up-to-zero claim is at least as strong as the claim read
through `ctrlNat`. -/
theorem k24_wrap_claim_upToZero_implies {v : Nat} {env : Dist.Launch Unit} {σ₀ : DistState}
    {C N : Nat} {σ : DistState}
    (h : ImplementsAll (k24WrapLaunch v env σ₀ C N) σ (fun f =>
      (∃ m, AfterNotifyCachedDispatchFrame N σ m ∧ m.numRanks = f.mem.numRanks ∧
        m.context = f.mem.context ∧ (∀ p, ¬ IsChannelCtrlAddr N p → m.cell p = f.mem.cell p) ∧
        ∀ s d : Fin N, ∀ slot : Fin 4,
          f.mem.cell (ctrlAddr s.val d.val slot) = zeroCell C N d.val "channel_start_offset") ∧
      K24ExtraCleared C N f.mem) ∧
    Completes (k24WrapLaunch v env σ₀ C N) σ) :
    ImplementsAll (k24WrapLaunch v env σ₀ C N) σ
      (fun f => AfterNotifyCachedDispatchFrame N σ (ctrlNat N f.mem) ∧
        K24ExtraCleared C N f.mem) ∧
    Completes (k24WrapLaunch v env σ₀ C N) σ :=
  ⟨⟨h.1.1, fun _ _ run hc => ⟨upToZero_ctrlNat (h.1.2 _ _ run hc).1, (h.1.2 _ _ run hc).2⟩⟩, h.2⟩

/-- UNSIGNED (round 22). **Strictness**: at `N = C = 2` the all-`nat`-zero memory
`mkNotifyState 2` meets the `ctrlNat` reading (against itself as the start state) but not the
up-to-zero postcondition, because its control words hold the hand zero `.of .nat 0`, not the
int32 zero. So the converse of `upToZero_ctrlNat` fails. -/
theorem k24_upToZero_strict :
    AfterNotifyCachedDispatchFrame 2 (mkNotifyState 2) (ctrlNat 2 (mkNotifyState 2)) ∧
    ¬ ∃ m, AfterNotifyCachedDispatchFrame 2 (mkNotifyState 2) m ∧
      m.numRanks = (mkNotifyState 2).numRanks ∧ m.context = (mkNotifyState 2).context ∧
      (∀ p, ¬ IsChannelCtrlAddr 2 p → m.cell p = (mkNotifyState 2).cell p) ∧
      ∀ s d : Fin 2, ∀ slot : Fin 4,
        (mkNotifyState 2).cell (ctrlAddr s.val d.val slot) = zeroCell 2 2 d.val "channel_start_offset" := by
  have hc : ∀ p, (ctrlNat 2 (mkNotifyState 2)).cell p = .of .nat 0 := by
    intro p
    by_cases hp : IsChannelCtrlAddr 2 p
    · rw [ctrlNat_on hp]; rfl
    · rw [ctrlNat_off hp]; rfl
  refine ⟨⟨rfl, ?_, fun s d => (hc _).trans rfl, fun d row j => (hc _).trans rfl,
    fun d row j => (hc _).trans rfl⟩, ?_⟩
  · intro s d
    exact ⟨hc _, hc _, hc _, hc _⟩
  · rintro ⟨m, -, -, -, -, hz⟩
    have h0 := hz ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
    rw [show (mkNotifyState 2).cell (ctrlAddr 0 0 ⟨0, by decide⟩) = .of .nat 0 from rfl] at h0
    exact (zeroCell_ne_nat0 2 2 0 "channel_start_offset").1 h0.symm

/-- UNSIGNED (round 22). **The up-to-zero control words refute K26's raw premise.** For `0 < N`,
a memory whose hand control words hold the int32 zero fails `#2613`'s K26
`Parametric.RingChannelZero N` (the `channelZero` field of `Parametric.AfterNotifyCachedDispatchState`),
which asks for `.of .nat 0`. So `k24_wrap_claim_upToZero` gives that premise only for the frame
witness `m` (that is, `ctrlNat N f.mem`), not for the raw `f.mem`. -/
theorem k24_upToZero_not_k26ChannelZero {C N : Nat} {fm : DistState} (hN : 0 < N)
    (hz : ∀ s d : Fin N, ∀ slot : Fin 4,
      fm.cell (ctrlAddr s.val d.val slot) = zeroCell C N d.val "channel_start_offset") :
    ¬ VeriTile.Bench.TileScaleDeepEPV1.Parametric.RingChannelZero N fm := fun h =>
  (zeroCell_ne_nat0 C N 0 "channel_start_offset").1
    ((hz ⟨0, hN⟩ ⟨0, hN⟩ ⟨0, by decide⟩).symm.trans (h.startOffZero ⟨0, hN⟩ ⟨0, hN⟩))

/-- UNSIGNED (round 22). **The dirty instance of `k24_wrap_claim_witness_w20` for the up-to-zero
companion**: the same premises, so `k24_wrap_claim_upToZero` holds at `N = 3`, `C = 3`, `v = 4`
from the dirty start `k24W20State`. -/
theorem k24_wrap_claim_upToZero_witness_w20 :
    ImplementsAll (k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3) k24W20State (fun f =>
      (∃ m, AfterNotifyCachedDispatchFrame 3 k24W20State m ∧ m.numRanks = f.mem.numRanks ∧
        m.context = f.mem.context ∧ (∀ p, ¬ IsChannelCtrlAddr 3 p → m.cell p = f.mem.cell p) ∧
        ∀ s d : Fin 3, ∀ slot : Fin 4,
          f.mem.cell (ctrlAddr s.val d.val slot) = zeroCell 3 3 d.val "channel_start_offset") ∧
      K24ExtraCleared 3 3 f.mem) ∧
    Completes (k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3) k24W20State :=
  k24_wrap_claim_upToZero 4 k24W20Env (by decide) rfl (by decide) (by decide) (by decide)
    (by simp [K24SignalSymm, k24W20Env])
    (fun r hr => by simp [k24W20Env, show r < 3 from hr]) (k24W20Env_roster 4 (mkNotifyState 3) 3).1
    numRanksCells_notify (k24W20Env_roster 4 (mkNotifyState 3) 3).2 rfl
    (fun r t _ _ => ⟨2 ^ 32 - 2 - t, k24W20State_bs r t⟩)
    (fun r t n _ _ h => by
      rw [k24W20State_bs] at h
      have h3 : (some (2 ^ 32 - 2 - t) : Option Nat) = some n :=
        congrArg (fun c : VeriTile.Triton.MemCell => c.readAs .nat) h
      have := Option.some.inj h3
      omega)

end Round22

#axiomsClean upToZero_ctrlNat
#axiomsClean k24_wrap_claim_upToZero_implies
#axiomsClean k24_upToZero_strict
#axiomsClean k24_upToZero_not_k26ChannelZero
#axiomsClean k24_wrap_claim_upToZero_witness_w20

#print axioms upToZero_ctrlNat
#print axioms k24_wrap_claim_upToZero_implies
#print axioms k24_upToZero_strict
#print axioms k24_upToZero_not_k26ChannelZero
#print axioms k24_wrap_claim_upToZero_witness_w20


/-! ## Round 23 (after #2946): the generated launch against the nested-walk launch (UNSIGNED)

Since #2946 the generated launch `genK24PLaunch` (`Nested.threadLaunchAt`) runs the loop-walk
program `Unroll.program`; the proofs above are stated on the nested-walk launch `genK24NLaunch`
(`Nested.program`, the generated program before #2946). The two have the same start
(`genK24P_start_N`: K24's body has no warp exchange site), the same launch fields, and the same
segment and next event at every error state and at every cursor at which no loop hides a site
(`genK24P_N_agree`, from `Unroll.program_eq_nested`). So under `K24NoLoopReach` every run of the
generated launch is a run of the nested-walk launch (`genK24P_run_N`). `K24NoLoopReach` is a
reachability fact of `Nested.program`; round 24 proves it (`genK24N_noLoopReach`, below). -/

section Round23Unroll

/-- UNSIGNED (round 23). K24's body has no warp exchange site. -/
theorem genBodyP_noWarp (N : Nat) : (WarpShuffle.rewrite (genBodyP N)).2 = 0 := by rfl

/-- UNSIGNED (round 28). K24's body has no `T.shuffle_elect` site. -/
theorem genBodyP_noElect (N : Nat) : ShuffleElect.hasElectL (genBodyP N) = Bool.false := by
  simp +decide [genBodyP, numRanksFact, SyncCut.declareThreads,
    BlocksCut.declare, k24PCode, tid, acq, ld220, if219, sync221, k24Clears, clearCall,
    Cursor.rendezvousCall, ShuffleElect.hasElectL, ShuffleElect.hasElectS, ShuffleElect.hasElectV,
    ShuffleElect.hasElectAs, ShuffleElect.hasElectIs, ShuffleElect.hasElectP]

/-- UNSIGNED (round 23; round 28 after #2804 P3/P4/P5(3A)/F11). The generated launch starts as the
nested-walk launch does: K24's body has no `T.thread_return()`, no warp exchange or
`T.shuffle_elect` site, and `Nested.preLowerBody` leaves it unchanged. -/
theorem genK24P_start_N (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N : Nat) : (genK24PLaunch plan env σ₀ C N).start = (genK24NLaunch plan env σ₀ C N).start := by
  have hpre : ∀ a : ScaleArgs, Nested.preLowerBody a (genBodyP N) = .ok (genBodyP N) := fun a =>
    Nested.preLowerBodyWith_id [] a (by rfl)
      (by intro b hb; rw [show Nested.arithIdxNamesStmts (genBodyP N) = [] from rfl] at hb; cases hb)
      (by rfl)
  have hs : ∀ a : ScaleArgs, Nested.generatedStart a σ₀ (genBodyP N) [] none =
      WarpShuffle.generatedStart a σ₀ (genBodyP N) [] none :=
    fun a => Nested.generatedStart_eq_warp (hpre a) (genBodyP_noElect N)
  show (Nested.threadLaunchAt plan env σ₀ (genThreadsP C N) (genBodyP N) []).start =
    (Nested.threadLaunch env σ₀ (genThreadsP C N) (genBodyP N) [] none _).start
  rw [← Unroll.threadLaunchLib_start (by rfl) (genBodyP_noWarp N)]
  funext actor
  simp only [Nested.threadLaunchAt, Unroll.threadLaunchLib, hs]
  cases ThreadReturn.uniformCheck (genBodyP N) <;> rfl

/-- UNSIGNED (round 23). **The two programs agree** at every error state and at every cursor at
which no loop hides a site in the continuation, or no site is in the local prefix. -/
theorem genK24P_N_agree (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N : Nat) (a : Agent) {pc : Except String Cursor}
    (hp : ∀ p, pc = .ok p → Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    ((genK24PLaunch plan env σ₀ C N).program a).segment pc =
        ((genK24NLaunch plan env σ₀ C N).program a).segment pc ∧
      ∀ σ, ((genK24PLaunch plan env σ₀ C N).program a).next pc σ =
        ((genK24NLaunch plan env σ₀ C N).program a).next pc σ := by
  simp only [genK24PLaunch, Nested.threadLaunchAt, Unroll.threadLaunchLib, genK24NLaunch,
    Nested.threadLaunch]
  rcases hc : genThreadsP C N a with _ | x
  · exact ⟨rfl, fun _ => rfl⟩
  · dsimp only
    by_cases hx : a = x.threadAgent
    · simp only [if_pos hx]
      cases pc with
      | error e => exact ⟨rfl, fun _ => rfl⟩
      | ok p => exact Unroll.program_eq_nested _ _ _ (hp p rfl)
    · simp only [if_neg hx]
      exact ⟨rfl, fun _ => rfl⟩

/-- UNSIGNED (round 23). **Reachability obligation (not an environment premise).** Every cursor
that an agent reaches in the nested-walk launch has no loop hiding a site in its continuation, or
no site in its local prefix: the condition of `Unroll.program_eq_nested`. Proved in round 24
(`genK24N_noLoopReach`). -/
def K24NoLoopReach (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N : Nat) : Prop :=
  ∀ a p, PCReach (genK24NLaunch plan env σ₀ C N) a (.ready (.ok p)) →
    Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false

/-! ### Round 24: `K24NoLoopReach` holds (UNSIGNED)

K24's body has no loop (`genBodyLP_nl`), and one step of `Nested.program` keeps the property that
no loop hides a site in the cursor's statements (`NestedNoLoopReach.next_nl`), so every cursor
that a thread of the nested-walk launch reaches has it (`genK24N_reach_nl`): the first disjunct
of `K24NoLoopReach`. With `genK24N_noLoopReach` the obligation is discharged, under the launch
shape premises `N < int32Limit` and `σ₀.numRanks = N` of the start. -/

/-- The `NL` invariant of a program state: a ready cursor has it, and so does every continuation
of a waiting one. -/
def CurNL : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NestedNoLoopReach.NL p
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NestedNoLoopReach.NL p

/-- UNSIGNED (round 24). The start cursor of a thread: K24's body has no loop. -/
theorem genBodyLP_nl (C N r tx : Nat) (σ₀ : DistState) :
    NestedNoLoopReach.NL (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) []) := by
  simp [NestedNoLoopReach.NL, Cursor.start, genBodyLP, k24PTail, k24Clears, numRanksFact,
    SyncCut.declareThreads, BlocksCut.declare, Cursor.rendezvousCall, tidL, acq, if219, ld220, clearCall,
    sync221, Macro.anyNestedList, Macro.anyNested, Unroll.loopHides]

/-- UNSIGNED (round 24). **Every program state reached in the nested-walk launch has `NL`.** -/
theorem genK24N_reach_nl (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N : Nat} (hN : N < int32Limit) (hσ : σ₀.numRanks = N) {a : Agent}
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK24NLaunch plan env σ₀ C N) a c) : CurNL c := by
  obtain ⟨pc0, hs0⟩ := pcReach_started h
  obtain ⟨r, tx, hr, htx, rfl⟩ := genK24P_start_some hs0
  have hprog := genK24P_program plan env σ₀ (C := C) hr htx
  induction h with
  | start h =>
    rw [genK24P_start plan env hr hN htx hσ, Option.some.injEq] at h
    subst h
    intro p hp
    cases hp
    exact genBodyLP_nl C N r tx σ₀
  | @next pc σ c _ hc ih =>
    rw [hprog] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := NestedNoLoopReach.next_nl (ctx := (genArgsP C N r tx).worker)
        (layout := (genArgsP C N r tx).signalRegion) (lib := genLibP plan C N r tx) σ (ih p rfl)
      revert hc hg
      generalize (Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion
        (genLibP plan C N r tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg h t k rfl
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-- UNSIGNED (round 24). **`K24NoLoopReach` is proved**, for every fill plan, under the launch
shape premises of the start. -/
theorem genK24N_noLoopReach (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N : Nat) (hN : N < int32Limit) (hσ : σ₀.numRanks = N) :
    K24NoLoopReach plan env σ₀ C N :=
  fun _ p h => .inl (genK24N_reach_nl plan env hN hσ h p rfl)

theorem genK24P_fire_N {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState} {C N : Nat}
    {s : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding}
    {w : Option VeriTile.Triton.MemCell} (f : Fire (genK24PLaunch plan env σ₀ C N) s x mem pend w) :
    Fire (genK24NLaunch plan env σ₀ C N) s x mem pend w := by
  cases f with
  | load a p m => exact .load a p m
  | store a p m u => exact .store a p m u
  | update a p m g => exact .update a p m g
  | fence a m => exact .fence a m
  | wait a c cmp n m old read enabled => exact .wait a c cmp n m old read enabled
  | bump a b old read => exact .bump a b old read
  | discardAdd a p n m old read => exact .discardAdd a p n m old read
  | initiate a t sizes => exact .initiate a t sizes

theorem genK24P_fireGroup_N {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState}
    {C N : Nat} {a : Agent} {s final : Machine} {es : List Emission}
    {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup (genK24PLaunch plan env σ₀ C N) a s es final vs) :
    FireGroup (genK24NLaunch plan env σ₀ C N) a s es final vs := by
  induction g with
  | nil => exact .nil _
  | cons access available ordered fire _ ih =>
    exact .cons access available ordered (genK24P_fire_N fire) ih

/-- UNSIGNED (round 23). One step of the generated launch from a state reachable in the
nested-walk launch is a step of the nested-walk launch, under `K24NoLoopReach`. -/
theorem genK24P_step_N {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState}
    {C N : Nat} (hL : K24NoLoopReach plan env σ₀ C N)
    {s t : Config (Except String Cursor)} {c : Choice}
    (hs : RunReach (genK24NLaunch plan env σ₀ C N) s)
    (st : step (genK24PLaunch plan env σ₀ C N) s c t) :
    step (genK24NLaunch plan env σ₀ C N) s c t := by
  cases st with
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    have hag := genK24P_N_agree plan env σ₀ C N a (pc := pc) fun p hp => by
      subst hp; exact hL a p (hs.1 _ _ atPC)
    rw [hag.2]
    exact .segment atPC (code.trans hag.1) owner access success
  | fire atPC owned events => exact .fire atPC owned (genK24P_fireGroup_N events)
  | deliver outstanding bound counter ordered disjointSignal access free =>
    exact .deliver outstanding bound counter ordered disjointSignal access free

/-- UNSIGNED (round 23). **Runs of the generated launch are runs of the nested-walk launch**,
with the same schedule and final configuration, under `K24NoLoopReach`. -/
theorem genK24P_run_N {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState}
    {C N : Nat} (hL : K24NoLoopReach plan env σ₀ C N) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK24PLaunch plan env σ₀ C N) ((genK24PLaunch plan env σ₀ C N).initial σ) sched f) :
    Run (genK24NLaunch plan env σ₀ C N) ((genK24NLaunch plan env σ₀ C N).initial σ) sched f := by
  have hi : (genK24PLaunch plan env σ₀ C N).initial σ = (genK24NLaunch plan env σ₀ C N).initial σ := by
    simp only [Launch.initial, genK24P_start_N]
  rw [hi] at run
  suffices ∀ s, RunReach (genK24NLaunch plan env σ₀ C N) s → ∀ {sched f},
      Run (genK24PLaunch plan env σ₀ C N) s sched f → Run (genK24NLaunch plan env σ₀ C N) s sched f from
    this _ (runReach_initial _ σ) run
  intro s hs sched f run
  induction run with
  | nil => exact .nil _
  | cons st _ ih =>
    have st' := genK24P_step_N hL hs st
    exact .cons st' (ih (runReach_step hs st'))

/-- UNSIGNED (round 23, round 24). **From runs of the generated launch to wrapper runs**: the
composition of `genK24P_run_N` with `k24Gen_to_wrap_sim`; round 24 discharges `K24NoLoopReach` by
`genK24N_noLoopReach` under the start shape premises `N < int32Limit` and `σ₀.numRanks = N`. -/
theorem k24GenU_to_wrap_sim (v : Nat) (env : Dist.Launch Unit) (σ₀ : DistState) (C N : Nat)
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N)
    {σ : DistState} {sched : Schedule} {f' : Config (Except String Cursor)}
    (run : Run (genK24PLaunch (plan128 v) env σ₀ C N)
      ((genK24PLaunch (plan128 v) env σ₀ C N).initial σ) sched f') :
    ∃ f, Run (k24WrapLaunch v env σ₀ C N) ((k24WrapLaunch v env σ₀ C N).initial σ) sched f ∧
      f.toMachine = f'.toMachine ∧ (Complete f' → Complete f) :=
  k24Gen_to_wrap_sim v env σ₀ C N (genK24P_run_N (genK24N_noLoopReach _ env σ₀ C N hN hσ) run)

end Round23Unroll

#axiomsClean genBodyP_noWarp
#axiomsClean genBodyP_noElect
#axiomsClean genK24P_start_N
#axiomsClean genK24P_N_agree
#axiomsClean genK24P_step_N
#axiomsClean genK24P_run_N
#axiomsClean k24GenU_to_wrap_sim
#axiomsClean genBodyLP_nl
#axiomsClean genK24N_reach_nl
#axiomsClean genK24N_noLoopReach

#print axioms genK24P_N_agree
#print axioms genK24P_run_N
#print axioms k24GenU_to_wrap_sim
#print axioms genK24N_reach_nl
#print axioms genK24N_noLoopReach

/-! ## Round 23 (owner list 84 item 3, option (a)): K26 on the `ctrlNat` image (UNSIGNED)

The owner chose option (a): `k24_wrap_claim`, read through `ctrlNat`, is the claim to sign, and a
separate bridge lemma runs K26 on the `ctrlNat` image of K24's final memory. The bridge below
needs only `#2613`'s K26 theorem on main (`Parametric.parametricCachedDispatch_correct`) and the
K24 start-state metadata premises of the hand-model bridge (`repairedK24_discharges_parametricCachedDispatch`).
It does not relate a K26 run from `ctrlNat N f.mem` to a K26 run from the raw `f.mem`; on the raw
memory the K26 premise fails (`k24_upToZero_not_k26ChannelZero`). -/

section Round23

open VeriTile.Bench.TileScaleDeepEPV1.Parametric (parametricCachedDispatchLaunch repairedRingVariant
  K26CachedDispatchPost)

/-- UNSIGNED (round 23, owner list 84 item 3). **The K26 bridge of `k24_wrap_claim`, on the
`ctrlNat` image.** Under the premises of `k24_wrap_claim` at `N = P.numRanks`, and with `#2613`'s
cached metadata of `P` in the K24 start memory `σ` (the three premises of the hand-model bridge
`repairedK24_discharges_parametricCachedDispatch`), every complete run of the wrapper launch ends
in a memory whose `ctrlNat` image meets `#2613`'s K26 premise
`Parametric.AfterNotifyCachedDispatchState P`, so the whole K26 theorem
`Parametric.parametricCachedDispatch_correct` holds for K26 started from `ctrlNat N f.mem`. -/
theorem k24Wrap_k26_on_ctrlNat (P : VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams)
    (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C : Nat}
    (hN : P.numRanks < int32Limit) (hσ : σ₀.numRanks = P.numRanks)
    (hcount : 128 * P.numRanks < 2 ^ 31) (hN128 : P.numRanks ≤ 128) (hC : 0 < C)
    (hsym : K24SignalSymm env) (hg : K24GridRank env P.numRanks)
    (hro : K24Roster P.numRanks (genK24PLaunch (plan128 v) env σ₀ C P.numRanks))
    (hw : NumRanksCells env.cells)
    (hinit : K24CounterInit (genK24PLaunch (plan128 v) env σ₀ C P.numRanks))
    {σ : DistState} (hnum : σ.numRanks = P.numRanks)
    (h1 : K24WordInitCounting P.numRanks σ) (h2 : K24WordInitBound P.numRanks σ)
    (hRankPrefix : ∀ s d : Fin P.numRanks,
      σ.cell (VeriTile.Bench.TileScaleDeepEPV1.Parametric.rankPrefixAddr s.val d.val) =
        .of .nat (P.endOffset s d))
    (hTopkIdx : ∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      σ.cell (VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvTopkIdxAddr d.val
        (P.startOffset s d + k) j.val) = .of .int (P.localExpertIdx s (P.routeToken s d k hk) d j))
    (hTopkWt : ∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      σ.cell (VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvTopkWeightAddr d.val
        (P.startOffset s d + k) j.val) =
        VeriTile.Triton.MemCell.real (P.localExpertWeight s (P.routeToken s d k hk) d j)) :
    ∀ sched f, Run (k24WrapLaunch v env σ₀ C P.numRanks)
      ((k24WrapLaunch v env σ₀ C P.numRanks).initial σ) sched f → Complete f →
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyCachedDispatchState P
      (ctrlNat P.numRanks f.mem) ∧
    SoundLaunch (parametricCachedDispatchLaunch P repairedRingVariant) ∧
    DRF (parametricCachedDispatchLaunch P repairedRingVariant) (ctrlNat P.numRanks f.mem) ∧
    (∀ s' g', Run (parametricCachedDispatchLaunch P repairedRingVariant)
        ((parametricCachedDispatchLaunch P repairedRingVariant).initial (ctrlNat P.numRanks f.mem)) s' g' →
      ¬ Fault (parametricCachedDispatchLaunch P repairedRingVariant) g') ∧
    CanCompleteFromEveryPrefix (parametricCachedDispatchLaunch P repairedRingVariant) (ctrlNat P.numRanks f.mem) ∧
    Completes (parametricCachedDispatchLaunch P repairedRingVariant) (ctrlNat P.numRanks f.mem) ∧
    ImplementsAll (parametricCachedDispatchLaunch P repairedRingVariant) (ctrlNat P.numRanks f.mem)
      (K26CachedDispatchPost P (ctrlNat P.numRanks f.mem)) := by
  intro sched f run hc
  have hf := ((k24_wrap_claim v env hN hσ hcount hN128 hC hsym hg hro hw hinit hnum h1 h2).1.2
    sched f run hc).1
  have hA : VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyCachedDispatchState P
      (ctrlNat P.numRanks f.mem) :=
    { numRanksEq := hf.1
      channelZero := ringChannelZero_to_parametric hf.2.1
      cachedRankPrefix := fun s d => (hf.2.2.1 s d).trans (hRankPrefix s d)
      cachedRecvTopkIdx := fun s d k hk j =>
        (hf.2.2.2.1 d (P.startOffset s d + k) j.val).trans (hTopkIdx s d k hk j)
      cachedRecvTopkWeight := fun s d k hk j =>
        (hf.2.2.2.2 d (P.startOffset s d + k) j.val).trans (hTopkWt s d k hk j) }
  exact ⟨hA, VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricCachedDispatch_correct P _ hA⟩


/-- UNSIGNED (round 23). **The same bridge from a run of the generated launch**, through
`k24GenU_to_wrap_sim` (round 24: with no obligation left): every complete generated run from `σ` ends in a memory whose `ctrlNat` image
meets `#2613`'s K26 premise, so `Parametric.parametricCachedDispatch_correct` applies to it. -/
theorem k24Gen_k26_on_ctrlNat (P : VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams)
    (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C : Nat}
    (hN : P.numRanks < int32Limit) (hσ : σ₀.numRanks = P.numRanks)
    (hcount : 128 * P.numRanks < 2 ^ 31) (hN128 : P.numRanks ≤ 128) (hC : 0 < C)
    (hsym : K24SignalSymm env) (hg : K24GridRank env P.numRanks)
    (hro : K24Roster P.numRanks (genK24PLaunch (plan128 v) env σ₀ C P.numRanks))
    (hw : NumRanksCells env.cells)
    (hinit : K24CounterInit (genK24PLaunch (plan128 v) env σ₀ C P.numRanks))
    {σ : DistState} (hnum : σ.numRanks = P.numRanks)
    (h1 : K24WordInitCounting P.numRanks σ) (h2 : K24WordInitBound P.numRanks σ)
    (hRankPrefix : ∀ s d : Fin P.numRanks,
      σ.cell (VeriTile.Bench.TileScaleDeepEPV1.Parametric.rankPrefixAddr s.val d.val) =
        .of .nat (P.endOffset s d))
    (hTopkIdx : ∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      σ.cell (VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvTopkIdxAddr d.val
        (P.startOffset s d + k) j.val) = .of .int (P.localExpertIdx s (P.routeToken s d k hk) d j))
    (hTopkWt : ∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      σ.cell (VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvTopkWeightAddr d.val
        (P.startOffset s d + k) j.val) =
        VeriTile.Triton.MemCell.real (P.localExpertWeight s (P.routeToken s d k hk) d j))
    {sched : Schedule} {f' : Config (Except String Cursor)}
    (run : Run (genK24PLaunch (plan128 v) env σ₀ C P.numRanks)
      ((genK24PLaunch (plan128 v) env σ₀ C P.numRanks).initial σ) sched f') (hc : Complete f') :
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyCachedDispatchState P
      (ctrlNat P.numRanks f'.mem) := by
  obtain ⟨f, r, hm, hcc⟩ := k24GenU_to_wrap_sim v env σ₀ C P.numRanks hN hσ run
  rw [show f'.mem = f.mem from (congrArg Machine.mem hm).symm]
  exact (k24Wrap_k26_on_ctrlNat P v env hN hσ hcount hN128 hC hsym hg hro hw hinit hnum h1 h2
    hRankPrefix hTopkIdx hTopkWt sched f r (hcc hc)).1

end Round23

#axiomsClean k24Wrap_k26_on_ctrlNat
#axiomsClean k24Gen_k26_on_ctrlNat

#print axioms k24Wrap_k26_on_ctrlNat
#print axioms k24Gen_k26_on_ctrlNat

end VeriTile.Bench.DeepEP.GeneratedK24Sim
