# Source mutation proposals

The eight classifications are **proposed, owner sign-off under #264**.
This is the unsigned generator for #1537. Parsing a mutant makes no claim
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

| Operator | Site | Proposed classification and reason |
| --- | --- | --- |
| Remove wait | A07 queue receiver | Real defect. The receiver loses its tail wait before the payload read. |
| Narrow scope | Fixed T01 producer | Real defect. GPU scope excludes the remote consumer publishing empty. |
| Omit fence | Fixed T01 consumer | Real defect. The remaining SHMEM fence does not order the loads before empty. |
| Noncoherent read | A07 queue receiver | Real defect. The sender writes the data read with `nc=True`. |
| Early read | Fixed T01 consumer | Real defect. One load moves ahead of the full wait. |
| Stage modulus | TileLang two-stage barrier fixture | Benign change. The stage count is exactly two. |
| Global operand | TileLang tail GEMM smoke example | Real defect. Global B has the right shape but the wrong storage tier for the [GEMM contract](TileLangSubset.md). |
| Weaken release | A07 queue sender | Real defect. Weakening the sender's tail publication from `release` to `relaxed` breaks the release-acquire synchronizes-with edge to the receiver's wait. |

The two-stage consumer on main already uses `% num_stages`. For that case
alone the baseline explicitly specializes the consumer's modulus to `% 2`.
The mutation restores the checked-in expression. It is a benign control.
For a non-equivalent case we need a three-stage parity-wait kernel using
`% 2` on main. With three stages at iteration 6 the phase is 0 modulo 2
and 2 modulo 3. No multi-stage defect is claimed for the two-stage fixture.
