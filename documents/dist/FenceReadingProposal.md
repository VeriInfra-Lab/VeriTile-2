# Optional same-PE delivery order for non-blocking puts

This file records the reviewed package for [#1799](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1799).
Signed by the owner on 2026-12-17 (owner list 45 item 14, 甲): the text and both K6 definitions below.
[Registry entry A25](PrimitiveSources.md#a25-fenced_nbi_delivery_before_same_pe_update)
is optional. Owner list 39 item 11 keeps D1 as the default.

## The documentation discrepancy

| Field | Record |
|---|---|
| ID | #1799, NVSHMEM 3.6.5, non-blocking put followed by a fence |
| Class | `undocumented reliance` (D1), under the [#1709 classification](../TargetLedger.md). The reliance is on the stronger guarantee. |
| Positive evidence | [E-NV1](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html#nvshmem-fence) covers “All operations on symmetric data objects” to a given PE. The ordering table marks the non-blocking put in the Fence column (E-NV3). |
| Conflicting evidence | [E-NV3, L-NV10](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/mem-model.html) says “Non-blocking operations are not ordered by calls to nvshmem_fence.” The next sentence points to quiet. |
| Consequence | In [LIT-c05](LitmusTable.md), under D1 a reader can observe the signal without a delivery guarantee for the payload. Under A25, the same issuer orders delivery before its signal on the target PE. The reader still needs a matching wait with the required visibility. |

Owner list 43 item 17(b) (2026-12-17, [coordinator
record](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1#issuecomment-7803499654))
counts this discrepancy as shared evidence for [F14 (K6)](FindingRecords.md#f14)
and [F24 (D3)](FindingRecords.md#f24). Both remain undocumented reliance.
The [finding records](finding_records.json) still contain 32 findings.

The [evidence index](PrimitiveSources.md#42-nvshmem) records both sides at
the same version. A proof under an extra premise cannot resolve the manual's
internal disagreement. Do not count a model
counterexample on an original kernel or an observed GPU failure from this
evidence.

## Registry entry A25

| Field | Record |
|---|---|
| Name | `fenced_nbi_delivery_before_same_pe_update` |
| Class | Semantic source, optional |
| Default | Disabled. Retain D1 and the existing LIT-c05 result. |
| Affected use | The K6 NBI put followed by fence and a later signal to the same peer, subject to the issuer condition. The coordinator owns the separate D3 application. |
| Statement SHA-256 | `700bea6366f4fec0d90ee257f50fe48e7d97112bc278e14e0938fe1dd1487938` over the UTF-8 paragraph below without its final line break. |

An opt-in reading of a same-thread NVSHMEM sequence at the version-of-record 3.6.5. Consider a non-blocking put P, a call F to nvshmem_fence, and a later update U to a symmetric data object. For a CTA-collective put or fence, each participating thread counts as an issuer of that operation under D4 and D7. Participation must be established at the particular put and fence occurrences. If the same issuing thread posts P before F and U after F, and P and U target the same PE, then P's delivery at that PE precedes the effect of U there. This includes an update by signal_op. The ordering concerns delivery at that PE only. In the K6 model a put targets one PE and the whole transfer is delivered as a unit. F need not complete P before returning. This premise supplies no edge between issuing threads, no CTA barrier, no remote reader acquire, no ordering to another PE and no guarantee of progress.

A25 attaches once to the existing transparent
history predicate in [the K6 client](../../bench/dist/K6FenceReading.lean).
Its full name is
`VeriTile.Bench.K6FenceReading.fenced_nbi_delivery_before_same_pe_update`.
The attribute on this predicate is the only registration for A25.

The approved scope includes the text above and both definitions below.
Their namespace is `VeriTile.Bench.K6FenceReading`. The first hash covers
the elaborated type and the second covers the definition including its body.

| Definition | Statement SHA-256 | Definition SHA-256 |
|---|---|---|
| `fenced_nbi_delivery_before_same_pe_update` | `87b1328317fd9f0ae7448bcff49d087dcc49992b865bc1b58db63394cefa944c` | `78baa5423dec0a2707a339c4d16e6b8b488630e3b803a4771f6f66ee7e6689e4` |
| `Participates` | `30d46135a6ca2cb2f9b8ff5cbbddc1732895571f3f6b46c3ac8f5de2fb357f42` | `7a308f84a27c090165cfaffb4b7a13dd7df899fb65b4c7ee96629bac3f54dc5b` |

The [registry checker](../../scripts/check_registry_affected_kernels.py)
also pins the UTF-8 source of both declarations, from `def` through the last
token of the body. These source hashes are separate from the elaborated
hashes above and need no Lean build.

## Proposed DL-21 and K6 wording

| Reading | Consequence at K6 |
|---|---|
| D1, default | The NBI payload and header puts at T04:233–247 do not gain delivery order from the fence at T04:261. The existing signed data and header race controls remove issuer quiet from the repaired variant. The original body has additional CTA issues. |
| Optional, conditional | On a complete two-barrier grid run satisfying the same-issuer, same-PE premise, each nonempty payload or dispatch-header delivery precedes its CTA's later SET. Thread zero participates in the collective put and the unconditional CTA fence. The earlier FP8 signal at T04:249–258 is outside the reading. |

DL-21 should keep both readings visible and link this proposal.
The choice of reading does not settle the first-use signal value,
the equality-wait hazard on reuse, the FP8 column mask, or any D3 claim.

## Independent K6 client

Import `bench.dist.K6FenceReading`. The production interface in
`VeriTile.Bench.K6FenceReading` takes
`fenced_nbi_delivery_before_same_pe_update h` explicitly. This predicate
checks all matching NBI put, fence and elected SET triples in
`h`. It requires delivery at the target PE before SET with the issue
index as the delivery ticket. There is no separate untagged order premise.
The module registers it once as A25 for itself and importing clients.
The built-in registry stays unchanged.

The CTA initiates the put and emits the fence. Thread zero signals.
`different_actors` checks both the distinct actors and the elected lane's
membership in the collective via `FenceCovers`. In the
[pinned source](../../bench/dist/tutorials/T04/04-deepseek-infer-all2all.py#L261),
the fence at T04:261 precedes the thread-zero branch at T04:262.
`Participates` interprets that CTA event for its own thread zero.
`elected_participates` discharges this condition at the exact fence
occurrence. No caller-supplied participation map or sibling-thread
coverage is used. This concerns the CTA projection, with no claim about
physical per-thread lowering.

`complete_sites` recovers the put, fence and SET locations on each route
in every completed `HostReturnGrid` run. `completed_deliveries` uses the
named premise at these locations, for both dispatch and combine and with
either setting of issuer quiet. It establishes history order only. It
adds no signed happens-before edge, race freedom or progress guarantee.

`strong_run` constructs a complete schedule satisfying the predicate for
either reach, given capacity, positive width and initialized host join
words. Starting from an empty pending queue, it takes an enabled program
step and delivers any new packet immediately. The K6 step bound limits
these choices. The trust report names the predicate for both
`completed_deliveries` and `strong_run`. Only the first assumes it. The
second proves it in the conclusion and assumes no delivery order. The trust
printer also lists the predicate when a probe proves or refutes it, including
`weak_excluded`, `header_after_fence` and `dispatch_without_quiet`.

[The probe](../../tests/lean/dist/K6FenceProbe.lean) exercises the interface.

- `dispatch_without_quiet` instantiates a two-rank grid at width 128 and
  own-rank reach. The packet and header on route 0 → 1 arrive before
  SET. The reciprocal EQ and host observation both execute. The final
  payload and header cells change from 7 to 41 and from 99 to 1.
- `weak_dispatch` places data and header issue at indices 5 and 7, the
  fence at 9 and SET at 15 with no header delivery in the prefix.
  `weak_excluded` proves this run fails the extra predicate.
- `header_after_fence` accepts a four-event history in which delivery
  occurs between fence and SET. This checks the filter alone and shows
  why immediate delivery is only a scheduling choice for the witness.
