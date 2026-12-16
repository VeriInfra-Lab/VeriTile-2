# Optional same-PE delivery order for non-blocking puts

Unsigned text for [#1799](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1799).
Owner list 39 item 11 keeps D1 as the default. The proposed reading requires
a separate signature. No entry here registers an assumption or changes a rule.

## The documentation discrepancy

| Field | Record |
|---|---|
| ID | #1799, NVSHMEM 3.6.5, non-blocking put followed by a fence |
| Class | `undocumented reliance` (D1), under the [#1709 classification](../TargetLedger.md). The reliance is on the stronger guarantee. |
| Positive evidence | [E-NV1](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html#nvshmem-fence) covers “All operations on symmetric data objects” to a given PE. The ordering table marks the non-blocking put in the Fence column (E-NV3). |
| Conflicting evidence | [E-NV3, L-NV10](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/mem-model.html) says “Non-blocking operations are not ordered by calls to nvshmem_fence.” The next sentence points to quiet. |
| Consequence | In [LIT-c05](LitmusTable.md), under D1 a reader can observe the signal without a delivery guarantee for the payload. Under the proposed reading, the same issuer orders delivery before its signal on the target PE. The reader still needs a matching wait with the required visibility. |

This record concerns the manual itself. The kernel-level reliance on the
stronger fence reading is already counted as F14 (K6) and F24 (D3) in the
[finding records](finding_records.json). The owner decides whether this record
is (a) a separate finding, which raises the total from 32 to 33, or
(b) evidence folded into F14 and F24, which leaves the total at 32.
Either way it adds no K6 or D3 finding.

The [evidence index](PrimitiveSources.md#42-nvshmem) records both sides at
the same version. A proof under an extra premise cannot resolve the manual's
internal disagreement. Do not count a model
counterexample on an original kernel or an observed GPU failure from this
evidence.

## Proposed registry entry

| Field | Draft |
|---|---|
| Name | `fenced_nbi_delivery_before_same_pe_update` |
| Class | Semantic source, optional |
| Default | Disabled. Retain D1 and the existing LIT-c05 result. |
| Affected use | The K6 NBI put followed by fence and a later signal to the same peer, subject to the issuer condition. The coordinator owns the separate D3 application. |
| Statement SHA-256 | `f8c9f05ec36febda538a5e039d53ec8eba184715fb365b41d2f59703d3504ac4` over the UTF-8 paragraph below without its final line break. |

An opt-in reading of a same-thread NVSHMEM sequence at the version-of-record 3.6.5. Consider a non-blocking put P, a call F to nvshmem_fence, and a later update U to a symmetric data object. If the same issuing thread posts P before F and U after F, and P and U target the same PE, then P's delivery at that PE precedes the effect of U there. This includes an update by signal_op. The ordering concerns delivery at that PE only. F need not complete P before returning. This premise supplies no edge between issuing threads, no CTA barrier, no remote reader acquire, no ordering to another PE and no guarantee of progress.

Proposed declaration in the assumption namespace after signature:

```lean
opaque fenced_nbi_delivery_before_same_pe_update : Prop
```

A proof using this reading must expose the premise in its type and in
`#print_trust_assumptions`. An opaque proposition alone cannot derive
a new ordering fact from a run of the current semantics. The application
must also identify the relevant put, fence, target, update and delivery
in the trace, and explicitly specify the additional ordering relation
used under the premise. An unrestricted implication to race freedom would
assume the conclusion. Keep the weak execution and its negative control.

## Proposed DL-21 and K6 wording

| Reading | Consequence at K6 |
|---|---|
| D1, default | The NBI payload and header puts at T04:233–247 do not gain delivery order from the fence at T04:261. The existing signed data and header race controls remove issuer quiet from the repaired variant. The original body has additional CTA issues. |
| Optional, conditional | If the thread responsible for the put also fences and then updates the same PE, this reading places delivery before that update. An earlier signal at T04:249–258 is outside the rule. The thread-0 publication still requires the issuer argument and CTA synchronization. The unsigned client establishes index order under the explicit filter. |

DL-21 should keep both readings visible and link this proposal.
The choice of reading does not settle the first-use signal value,
the equality-wait hazard on reuse, the FP8 column mask, or any D3 claim.

## Independent K6 client

[The checked client](../../tests/lean/dist/K6FenceProbe.lean) keeps the
reading as an explicit hypothesis on histories pending signature.
The client names the K6 trace predicate and attaches test-only metadata
for the trust printer. Both strong results report the semantic-source
premise. The weak control needs none. No production module imports the
client. The built-in registry stays unchanged. At signature, replace
the test metadata with the signed entry and connect its interpretation
to the trace predicate. The opaque proposition alone implies no order.

The CTA initiates the put and emits the fence. Thread zero signals.
`different_actors` checks the difference and `FenceCovers` membership.
The source fence at T04:261 is outside the thread-zero branch.
Participation at that fence is still explicit in `delivery_before_set`.
`complete_sites` recovers the put, fence and SET positions from the actual
program projection in every complete grid run. `completed_deliveries`
uses the proposed ordering at that fence with participation explicit.
The conclusion covers nonempty transfers to the same peer, with a
delivery ticket matching the initiation index. It does not imply a
signed happens-before edge, race freedom or progress.

On the two-barrier dispatch control `weak_dispatch` places data and
header issue at indices 5 and 7, the fence at 9 and SET at 15, before
the header delivery. Counting thread zero as a fence
participant excludes that prefix under the stronger reading.
