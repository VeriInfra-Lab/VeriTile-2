# Model limitations of the distributed event model

A model limitation is a place where the signed event model gives an order or an
outcome that the documentation does not give, or, as in ML2, keeps a source-model
reading that the pinned lowering does not follow. The owner has decided to keep
the model unchanged for now. No theorem takes a limitation as an assumption,
and `#print_trust_assumptions` does not print it. A result that depends on one is still proved in the model, but it is not supported
by the documentation of record, so a ledger row or a report that cites such a
result names the limitation. Each limitation has a number that does not change.

Vocabulary as in [LitmusTable.md](LitmusTable.md) and
[PrimitiveSources.md](PrimitiveSources.md).

## ML1. A system-scope CUDA atomic edge carries an NVSHMEM delivery to a third rank

- **Row.** [LIT-c10](LitmusTable.md#lit-c10-put-to-a-relay-quiet-signal-the-relay-waits-on-its-own-signal-passes-a-system-scope-barrier-and-a-third-rank-gets-the-data),
  mark N for the third rank.
- **Decision.** Owner, 2026-12-10, on
  [#1462](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1462): option (d).
  The D3 protocol is changed so that the relay forwards with put, `quiet` and
  signal, and each reader waits on its own signal. The core change of option
  (b) is not made now. LIT-c10 is recorded here, not registered as an
  assumption.
- **What the model does.** In the signed `Mode.Pairs`
  ([`Access.lean`](../../VeriTile/Dist/Event/Access.lean)) only the clause for
  two `shmem` modes has a `reach` condition; the clause for two CUDA atomics
  has no reach or cell condition (it checks the orders and scope coverage). Under `reach = .ownRank`, a delivery to a cell of
  rank r is ordered before rank r's own wait, and a cross-rank `.atomic .sys`
  pair from rank r then carries the same cell to an agent of another rank. The
  same holds when a hand-written `Transfer` has an `.atomic .sys` completion:
  its completion is itself a CUDA release and pairs with an `.atomic .sys`
  acquire on any rank. No sentence of NVSHMEM 3.6.5 or of the CUDA C++ model
  gives this order on a system with both NVLink and InfiniBand (LIT-c10,
  "What is missing").
- **Consequence.** A result under `.ownRank` (or for every `reach`) that orders
  an NVSHMEM-delivered cell before an access by a rank other than the cell's
  destination through a cross-rank `.atomic .sys` edge holds in the model only.
  Under `.global` the `shmem` clause already gives such an order, as D2 takes
  for a system with NVLink alone.
- **Check.** [`scripts/check_sys_transfer_launches.py`](../../scripts/check_sys_transfer_launches.py),
  run by `scripts/local_gate.sh`, lists every `Launch` whose reach is not
  `.global` and which has an `.atomic .sys` access and a transfer, and every
  hand-written `Transfer` completed by an `.atomic .sys` bump. Each listed site
  has a reviewed reason in
  [`scripts/sys-transfer-launches.tsv`](../../scripts/sys-transfer-launches.tsv);
  the gate fails on a site that is not listed. The scan is textual; its limits
  are in the script's docstring.
- **Audit of 2026-12-10** (fork `coordinator/1462-litmus` at `f2b1d0f36`). The
  question for each site: does a merged theorem carry an NVSHMEM-delivered cell
  to a rank other than its destination through a cross-rank `.atomic .sys`
  edge?

  | Where | Uses ML1 | Why |
  | --- | --- | --- |
  | D3 `RepairedModel.d3Launch` (#1454): `repaired_drf`, and `repaired_safe`, `repaired_completes`, `repaired_implements_all` through it; their `.ownRank` instances in `tests/lean/dist/D3RepairedModel.lean` | yes | `ordered_write_access` orders the relay's delivered `relayDataCell` before the third rank's get by `hb_quiet_relay` and then the K11 `.atomic .sys` edge `hb_intra`, for every `reach`. Superseded by the P5 redo of the D3 protocol (owner decision above) |
  | `tests/lean/dist/HBAsyncRegression.lean`, `waited_read_ordered` | yes, test only | A hand-written put with an `.atomic .sys` completion; the reader `b` is any agent, so of any rank. A #55 regression with no kernel claim |
  | The other 22 listed launches (T04, T05, T06, D4, D5, Staging, tests) | no | No transfer in the launch, or every delivered cell is accessed only by its destination rank; reasons per site in the allowlist |
  | The other 4 hand-written `.atomic .sys` completions | no | Reader on the destination rank (`FrozenDist.completionEdge`, `Transfer.lean` example), or a signal-only delivery with no data cell (`JudgmentVariants`) |
  | The 48 files of `tests/lean/dist` that mention `.sys`, 42 of them with `.atomic .sys` (the owner's item says 43, a count with another pattern or at an earlier commit; all 48 were read) | no, except the two rows above | Most have no transfer event (lowering tests, or `noInit`/`notInFlight` lemmas); `HBRound` orders CUDA atomic bumps only; `FrozenDist` reads at the destination rank |
  | D4 and D5 `CounterRepair` | no | `paired_updates`, `pair_history` and `repaired_counter_syncEdge` order two counter updates of CTAs on the same rank; the D4 ring's NVSHMEM `SET` (`remoteSet`) appears only in source-evaluation equalities and is carried no further |
  | D2 part 2, PR [#1448](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1448) (open, unmerged) | no | `FlagReuse` projects to the K11 CAS groups with no transfer; `ExchangeBridge` is syntactic. D2's gets read source cells written by CUDA threads, and the delivered cells are read by the issuing rank |

## ML2. Volatile offset loads in K25 and K26

- **Decision.** Owner list 40 item 7, 2026-12-16, confirmed by the
  [independent review on #1798](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1798#issuecomment-7765171586).
  F22 is withdrawn from the counts and all reports. A7 and
  [LIT-b12](LitmusTable.md) retain their conditional source-model reading.
- **Direction.** In ML2 the A7 reading is stricter than the pinned lowering.
  The A6 acquire reading of `T.wait_ne` goes the other way. The pinned spin
  loop supplies no acquire.
- **Source model.** At TileScale `9ba8a605`, the offset loads in
  [K25](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/dispatch.py#L431-L434)
  and [K26](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/dispatch.py#L673-L676)
  omit the scope. A7 uses the [default `gpu`](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/tilelang/language/builtin.py#L1015-L1023).
  Under E-CU2 this leaves a cross-rank conflict with the system-relaxed
  stores at `DD:314, 316, 584, 586`.
- **Pinned lowering.** Both `gpu` and `sys` select
  [`ld.volatile.global`](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/src/tl_templates/cuda/ldst.h#L195-L198).
  [PTX ISA 9.5 §8.4.2](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#volatile-operation)
  gives it system-scope relaxed semantics with additional implementation
  constraints. The [`T.wait_ne` loop](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/src/tl_templates/cuda/sync.h#L197-L204)
  also spins on a volatile load. Neither operation supplies acquire ordering.
  The words carry the offsets themselves. Queue payload publication uses
  separate release/acquire tail accesses (`DD:412–418, 453, 654–660, 695`).
- **Boundary.** The scope mismatch disappears at the template level.
  [PTX §8.7](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#morally-strong-operations)
  also requires the same proxy and complete overlap. The accesses cover
  the same int32 word. Peer virtual aliases, platform support and compiled
  binaries remain unchecked. This gives no kernel correctness claim and
  leaves the relaxed head stores (`DD:511, 740`, G2) open.

## ML3. Standalone `signal_op` executes synchronously in program order (`Fire.bump`)

- **Decision.** Owner list 45 item 17, 2026-12-17, on
  [#1654](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1654) (DL-38):
  option B. Keep `Fire.bump` synchronous without changing frozen core
  semantics; tighten the region-free elected-signal (2B) front-end guard in
  [`Segments.lean`](../../VeriTile/Dist/Frontend/TritonDist/Segments.lean) so
  every non-final 2B `signal_op` requires `libshmem_device.quiet()` before the
  closing CTA `__syncthreads()` or cooperative `barrier_on_this_grid` and
  before any subsequent `signal_op`, while keeping a single terminal
  `signal_op` accepted as in T04 K6.
- **What the model does.**
  - [`Shmem.lean`](../../VeriTile/Dist/Frontend/TritonDist/Shmem.lean)
    (lines 157–162) lowers `.signalOp` directly to a non-transfer bump event
    `Result.event (.bump ⟨.word word, op, value, .shmem .release⟩)` rather than
    an asynchronous `Transfer`.
  - [`Exec.lean`](../../VeriTile/Dist/Exec.lean) (lines 143–146) executes
    `Fire.bump` immediately against `s.mem` via `bumpMem`, leaves `s.pending`
    unchanged, and appends `.issued a x` to `s.history`. Because standalone
    `signal_op` never enters `s.pending`, `PendingFence` cannot reorder two
    standalone `signal_op` updates issued by one agent.
  - [`HB.lean`](../../VeriTile/Dist/HB.lean) (line 139) places same-agent
    emissions in program order (`DirectHB`), so two unquieted, unfenced
    standalone `signal_op` updates by one agent to the same word execute in
    program order only and cannot race or reorder.
- **Direction and NVSHMEM specification.** Here the model is strictly stronger
  than NVSHMEM 3.6.5 (same direction as ML1). In
  [PrimitiveSources.md](PrimitiveSources.md), E-NV10 and E-NV12 record only
  `nvshmemx_signal_op` atomicity ("atomically updates `sig_addr` with `signal`
  using operation `sig_op` on the specified PE"), E-NV1–E-NV3 record
  `nvshmem_fence`, `nvshmem_quiet`, and the NVSHMEM 3.6.5 memory-ordering
  rules, and E-NV8 quotes NVSHMEM 3.6.5 `nvshmem_put_signal`: *"Without a
  memory-ordering operation, there is no implied ordering between the signal
  update of a put-with-signal routine and another data transfer."* Under the
  documentation rule of [PrimitiveSources.md](PrimitiveSources.md) §1 (no
  unstated guarantee holds), NVSHMEM 3.6.5 states no ordering between two
  remote signal updates from one PE to the same word (nor between an unquieted
  `signal_op` and a subsequent `putmem_signal_*`) without an intervening
  `nvshmem_fence` or `nvshmem_quiet`.
- **Front-end guard (option B).** On the region-free elected-signal (2B) path
  (`threadZeroStatements` / `checkElectedReleaseExit` in
  [`Segments.lean`](../../VeriTile/Dist/Frontend/TritonDist/Segments.lean)),
  every non-final `signal_op` requires `libshmem_device.quiet()` followed by a
  closing CTA `__syncthreads()` or cooperative `barrier_on_this_grid` before
  any subsequent CTA work or subsequent `signal_op`, and a single 2B elected
  branch may issue at most one `signal_op` per execution path. A single
  terminal `signal_op` stays accepted whether bare (as in T04 K6) or followed
  only by a closing CTA `__syncthreads()` or cooperative
  `barrier_on_this_grid` with no subsequent CTA work or elected branch. A13
  reading 3
  ([`CheckedLaneScope.lean`](../../VeriTile/Dist/Frontend/TritonDist/CheckedLaneScope.lean))
  already requires `quiet()` and a closing barrier after each elected signal
  branch; plain CTA `signal_op` calls outside 2B remain governed by the core
  synchronous `Fire.bump` rule recorded here.
- **Signed-row census (2026-12-17).** `0 / 334` signed rows in
  [`FrozenStatements.tsv`](FrozenStatements.tsv) depend on the relative order
  of two unquieted same-agent signal updates to the same word. Only Tutorial 04
  K6 uses the 2B elected-signal path, and each K6 CTA issues a single terminal
  `signal_op` per launch to its own `(peer, word)`.
