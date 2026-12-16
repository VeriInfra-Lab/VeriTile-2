# Source mutation proposals

The eight classifications are **signed by the owner on 2026-12-14 under #264**.
The omit-fence and noncoherent-load rows follow the owner decision of
2026-12-13 (#264, #265).
The generator comes from #1537. Parsing a mutant makes no claim
about a GPU run, a lowering result or the detection rate of any checker.

Run `python3 -B -m scripts.eval.mutate` from the repository root to rebuild
[the proposals](../experiments/eval/mutants/proposals.json). Use `--check`
for a read-only comparison or `--output PATH` for another destination.
Run `python3 -B -m unittest scripts.eval.test_mutate` for the replay and
single-edit controls. Neither command imports a kernel.

Each record identifies the source by path and SHA-256. Starting with those
bytes in a disposable tree, apply the optional unified diff in
`baseline_patch`, then the single mutation in `mutation_patch`.
An empty baseline patch means the input is exactly the file on main.
The tests undo just the named edit at a fixed site and compare the entire
result with the baseline. Source edits require reviewing those sites again.

| Operator | Site | Classification and reason |
| --- | --- | --- |
| Remove wait | A07 queue receiver | Real defect. The receiver can read the payload before the sender publishes the tail. |
| Narrow scope | Fixed T01 producer | Real defect. The producer's empty wait no longer covers the peer consumer. |
| Omit fence | Fixed T01 consumer | Surviving mutant, equivalent under the model. Under A2 the notify is a system-scope atomic release and under W2 the fence adds no sync edge, so the model accepts the mutant. A hardware defect depends on A2, which is untested. |
| Noncoherent read | A07 queue receiver | Violates a source restriction, not detected. The nc=True load of peer-written data violates E-TS5. The model lowers it to the same plain load as the control. |
| Early read | Fixed T01 consumer | Real defect. The consumer reads the slot before acquiring its full flag. |
| Stage modulus | TileLang two-stage barrier fixture | Benign change. With exactly two stages the stage count equals the parity modulus. |
| Global operand | TileLang tail GEMM smoke example | Real defect. The same-shaped global B operand violates the GEMM input storage contract. |
| Weaken release | A07 queue sender | Real defect. Weakening the sender's tail publication from release to relaxed breaks the release-acquire synchronizes-with edge to the receiver's wait. |

**Limits.** The table quotes the classification and reason of each record in [the proposals](../experiments/eval/mutants/proposals.json); the JSON is the signed text. No row is a hardware conclusion: no classification rests on compiling a mutant or running it on a GPU, and the generator only parses the mutants. The E.2 verdicts for the A07 and T01 rows use hand-transcribed two-rank, one-word fixtures that collapse each rank to one lane. The omit-fence equivalence holds only under the model and is checked by S5 on one two-round replay (`omit_fence_limit`) and on the outputs of the one-round fixture (`omit_fence_output`); it uses A2 (the notify is a system-scope atomic release by the calling thread, which assumes nothing about stores issued by other threads) and the collapse of each rank to one lane, which for the full block rests on D8 (`__syncthreads` orders the other threads' accesses before the notify). The narrow-scope verdict rests on S5 alone, on one two-round replay; the model has no output-error theorem and no data-race theorem for it. A07 is a minimal program rewritten from TileScale documentation prose, not an example kernel; the E.2 verdicts neither compiled it nor passed it through front-end admission. Global operand makes no claim that the compiler or a GPU rejects the global B operand: its refutation uses the conservative GEMM preconditions `supportConservative` (A5.3, #97), which were unsigned when these rows were signed; this signature does not cover them. The deliverable's fence is met by omitting the W2 helper `__fence`. Not generated among the eight records: widening `"gpu"` to `"sys"` (no device-scope wait in the sources), omitting `quiet` (no call), omitting `libshmem_device.fence()` (T01 lines 133 and 166; follow-up #1626), and overwriting before the empty flag (not a single edit; the deliverable's "or" is met by early read).

E.2 (#265) tally: five detected (remove wait, narrow scope, early read,
global operand, weaken release), one benign control (stage modulus), one
surviving mutant (omit fence) and one undetected source-restriction
violation (noncoherent read). Weaken release (#1592) is the replacement
for omit fence that is a defect under the model; it is detected as an S4
data race (`weaken_release_refuted`) and fails S5 on its tail handoff
(`weaken_release_scope`). #1593 adds the front-end E-TS5 check
(`Program.noncoherentLoadsAccepted`, flagging the quoted form of the
mutant, while the S2 model still lowers it as the control's plain load and
the E.2 Python fixture does not pass through `Program.accepted`; TileScale
admission of `T.ld` is #1606, and any change to the E.2 classification
stays with the owner under #264 and #265).

Follow-up #1625 adds a ninth record in
[the proposals](../experiments/eval/mutants/proposals.json) (`remove-wait` on
the fixed T01 consumer, deleting `dl.wait` and its coupled `dl.consume_token`,
classification `real defect`, signed by the owner on 2026-12-15 under #1625).
Its E.2 refutation `t01_remove_wait_refuted` in
[DistEvalMutants.lean](../tests/lean/DistEvalMutants.lean) shows that dropping
the consumer wait on `Queue.t01` admits an output violation under both `.eq`
and `.ge` wait comparators. The eight-row table, Limits paragraph and tally
above are the #264 signature and stay unchanged; the ninth and tenth records
are in the table at the end of this section.

Follow-up #1626 adds a tenth record (`omit-shmem-fence`,
signed by the owner on 2026-12-15 under #1626) to
[the proposals](../experiments/eval/mutants/proposals.json), leaving the eight
#264-signed records and lines 1–33 above unchanged. It omits the fixed T01
producer's `libshmem_device.fence()` at line 133 (the other site, consumer
line 166, follows the consumer's queue load and local store; neither site has a
pending NVSHMEM put). Its
classification is `surviving mutant, equivalent under the model`. In
[DistEvalMutants.lean](../tests/lean/DistEvalMutants.lean),
`omit_shmem_fence_no_sync_edge` confirms that `.fence (.shmem .release)` forms
no `SyncEdge` (`releaseOf? = none`, `acquireOf? = none`) and that
`PendingFence` is false when `s.pending = []` (under D1/D7 an NVSHMEM fence
only constrains pending blocking puts before shmem-mode signals, whereas T01
uses plain `tl.store` and `dl.notify(..., comm_scope="intra_node")` modeled as
`.atomic .sys .release` under A2); `omit_shmem_fence_limit` checks all three
S5 handoffs on the two-round replay with producer `.fence (.shmem .release)`
count dropping from 2 (`original_shmem_pairs`) to 0 while consumer's 2 and
both W2 helpers remain (`omit_cons_shmem_fence_limit` checks consumer line 166
similarly); `omit_shmem_fence_scope_control` rules out any completed S5
counterexample across all schedules for producer, consumer, or dual omission;
and `omit_shmem_fence_output` rules out any wrong output on the one-round
fixture across all schedules. Limits: this equivalence holds only under the
hand-transcribed two-rank, one-word E.2 model collapsing each rank to one lane
(resting on A2 for `dl.notify`, D1/D7 for `libshmem_device.fence()`, and D8
for `__syncthreads` across the full block); it makes no compilation, front-end
admission, or GPU hardware claim. The model is insensitive to this fence;
this does not show that the fence can be removed from the real program.

| Operator | Site | Classification and reason |
| --- | --- | --- |
| Remove wait | Fixed T01 consumer | Real defect. Removing the consumer's full wait (and its token consumption) lets the consumer read the queue slot before the producer publishes it. |
| Omit shmem fence | Fixed T01 producer | Surviving mutant, equivalent under the model. Under A2 the notify is a system-scope atomic release, the producer issues a plain remote store rather than an NVSHMEM blocking put, and under D1/D7 libshmem_device.fence() only constrains pending blocking puts before shmem-mode signals without adding a sync edge, so the model accepts the mutant. A hardware defect depends on A2 and the CUDA-fence helper, which are untested. The model is insensitive to this fence; this does not show that the fence can be removed from the real program. |

These two classifications are **signed by the owner on 2026-12-15** (owner
list 34, #1625 and #1626); as for the eight records above, the JSON is the
signed text. E.2 (#265) tally over the ten records: six detected (the five
above and remove wait on fixed T01), one benign control (stage modulus), two
surviving mutants (omit fence, omit shmem fence) and one undetected
source-restriction violation (noncoherent read).

The two-stage consumer on main already uses `% num_stages`. For that case
alone the baseline explicitly specializes the consumer's modulus to `% 2`.
The mutation restores the checked-in expression. It is a benign control.
For a non-equivalent case we need a three-stage parity-wait kernel using
`% 2` on main. With three stages at iteration 6 the phase is 0 modulo 2
and 2 modulo 3. No multi-stage defect is claimed for the two-stage fixture.
