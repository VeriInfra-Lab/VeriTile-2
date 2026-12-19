# Tutorial 02 device allgather

Import `bench.dist.tutorials.T02.Correct` and use `RouteB.implementsAll_completes`. Given the initialized local FP16 slices and a signed `CellWrites` implementation, it gives an S4 `Completes` witness and proves that **every complete run** returns the signed S7 `allGather` on every destination rank. The launch checks the physical CTA against the job owner on every program query. Every reachable prefix is race-free and fault-free. A waiting CTA can take its own next step because its source chunk is disjoint from every destination of an in-flight transfer. Each row contains the sender's complete contiguous chunk in rank order. At one rank the repaired dispatch has no transfer and retains its initialized local input.

- [Source](Source.lean) binds the five scalar ABI arguments, rank, CTA and the two symmetric allocations. The contiguous payload mapping uses two bytes per FP16 element. The signal buffer uses one eight-byte word per rank.
- [SourceTrace](SourceTrace.lean) evaluates the actual [pinned quotation](../Kernels.lean) with `Body.start`, `Cursor.prepare` and `Cursor.resume` through return. For all rank counts, in-range ranks, CTA indices, widths and dispatch bounds, the original body emits exactly its put-with-signal or returns without an event. `active_job_iff_source_issues` identifies the S4 job selection with this executed source branch at the host's repaired `num_ranks - 1` bound. `register_only` checks the actual signed statement footprints of all ordinary code. `sourceLaunch` takes its event from the source projection. The repository's event and physical-cell interpretation supplies the copy semantics.
- [Contract](../Contract.lean) shows that the repaired bound selects each remote peer exactly once. [Delivery](Delivery.lean) proves chunk placement from the issue-time snapshot. [AllSchedules](AllSchedules.lean) tracks each pair through the cursor and outstanding transfers in an arbitrary run.
- [Schedule](Schedule.lean) constructs an actual completing schedule for every rank count and width. [Race](Race.lean) proves its history race-free from the disjoint physical chunks and signal words. The checked, unfrozen `Completes` predicate requires one such schedule, using signed `Run` and `Complete`. `source_drf` proves race freedom for every reachable prefix. The result theorem covers all completed schedules.
- [Correct](../Correct.lean) instantiates the source launch on two ranks with the four distinct FP16 values 1 through 4. In `Example.missingWait` the sender can return before engine delivery. The receiver still holds its zero sentinel, and the signed plain load is blocked by `InFlight`.

The theorem starts after input initialization and concerns the repaired **device push phase**. The original bound also projects, including its final self-put. The correctness result uses the repaired bound. The separate host copy-engine pull phase, platform visibility and execution of Python on a GPU have their own assumptions. The pinned Python AST check detects removal of the final barrier. Dropping the `Complete` premise that models completion before the host read admits the stale remote cell exhibited by `Example.missingWait`. The actual ordering point before the final host read is the all-PE stream barrier at pinned line 207. Its topology and current-stream conditions are detailed in the [source report](../REPORT.md).

The launch sets `collectiveReady := true` as an explicit environment assumption. Lean uses unbounded natural numbers for rank, CTA index, chunk width and dispatch bound. The device ABI represents the scalar arguments with 32- or 64-bit words.

[Dispatch](../Dispatch.lean) takes the host grid and dispatch bound separately. Its `active_cta` theorem recovers the physical rank and PID for every in-grid active CTA and proves it issues the event obtained by executing the full quotation. At `n-1`, `repaired_implementsAll_completes` gives the same safety, completion and physical result for this dispatch. At the original bound `n`, [OriginalRace](../OriginalRace.lean) constructs a five-step run for every `n ≥ 2` and positive width. On rank zero, PID `n−1` delivers its self-transfer to `payload[0]`. PID 0 then snapshots that cell for rank one. Their adjacent write/read occurrences lack an HB edge. On the same initial memory, the repaired bound excludes this race.

## Signature scope

The free parameters are the rank count `n`, chunk width, input rank tensor, initial distributed state and a `CellWrites` implementation satisfying its read, frame and commutation laws. `Inputs` constrains only the initial local payload slices. The state field `s.numRanks` is unconstrained, including when it differs from the launch’s `n`. The repaired statements admit zero ranks or zero width.

The source instantiation fixes `size_per_elem = 2`, `signal_target = 1`, whole-CTA execution, identity transfer order, equality wait reading and the contiguous FP16 `byteRange` in [Source](Source.lean). The payload and ready allocations are symmetric. The environment supplies collective readiness. In the explicit dispatch, CTAs with `pid ≥ bound` are absent from the modeled roster.

The following fixed choices determine which executions the signature covers.

| Fixed choice | Effect on the witness |
| --- | --- |
| Global reach | Both ranks can address the peer's symmetric allocation. The result compares the actual destination cells. |
| One PID coordinate per rank | `gridRank := fun _ => 1` matches the single coordinate in each CTA `⟨r, [p]⟩`. `SoundLaunch.pidLength` checks the shape. |
| Zero abstract counters | `abstractInitial := fun _ => 0` starts the delivered counters at zero. Delivery must occur in the completing run. |
| Empty barrier rosters | `roster := fun _ => none` supplies no collective barrier participants. Device work starts from the selected CTA jobs and uses put-with-signal. |
| Grid and active set | The host supplies one CTA per PID below `n` on each rank. The launch selects only CTAs with `r < n` and `p < bound`. At the repaired two-rank bound each rank still sends to its peer. |
| Blocking put | `nbi = false` reads the source at initiation. The five-step original race uses that source read. |
| Signal operation | Delivery sets 1 with SHMEM release mode. The destination has one ready word per sender, so distinct senders use distinct flag addresses. |
| PID and registers | `sourceState` returns `p` on each PID axis. The body reads axis zero. Starting with default registers, it installs only the five launch scalars; executing the quoted body computes the remaining registers. |
| Buffer names | The quoted kernel binds `payload` and `ready` to separate symmetric regions. The registered source trace checks the transferred payload and signal addresses. |
| Empty dimensions | At zero ranks or zero width the all-cell output quantification is vacuous. The two-by-two instances below require four distinct values and an observable change to memory. |

[Example.inst](../Correct.lean) and [Example.instD](../OriginalRace.lean) instantiate the final source and dispatch judgments with two ranks, two cells each, four distinct values and the committed writer. The initial state fails the output predicate. `Example.twoRanks` witnesses a complete run from that state. The device kernel issues a put-with-signal and contains no signal wait. The proof assumes completed delivery before observation at the host barrier. Its stale-prefix counterexample is `Example.missingWait`. [Completion](Completion.lean) combines the run length bound with a proof that every terminal state is complete. A queued put can deliver because there are no fences and the remaining puts target disjoint chunks. The [bridge test](../../../../../tests/lean/dist/Tutorial02SourceBridge.lean) extends the exact incomplete prefix from `Example.missingWait` and compares both dispatch bounds at the pinned host dimensions. The new results in #1735 await signature.

From the repository root:

```bash
python3 bench/dist/tutorials/T02/check_sources.py
lake build bench.dist.tutorials.T02.Correct
lake env lean bench/dist/tutorials/T02/Correct.lean
```
