# D2 cw c1: branch-structured trial

[Owner decision c1 (1)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/183#issuecomment-7513282102)
authorizes the lower-reduction proof of the same root, without changing
the source delta, signed A9/A14, main base, or gate configuration.
Main base remains `f9b9809a5db0b30a18465d1222c27d82e307cd97`.
The previous [stop checkpoint](../cw-stop-2026-12-08/README.md) remains
historical evidence, not a successful trial.

## First diagnostic (not a proof)

The verbatim archived trial was copied to a scratch file and run with
`timeout 30m lake env lean --tstack=262144 /tmp/vt988-c1-stack-diagnostic.lean`
(262144 KiB / 256 MiB Lean thread stack). The input hashes, timestamps
and exit status are in [stack-diagnostic-input.txt](stack-diagnostic-input.txt).
It exited 1 and revealed old proof-file syntax errors (bare DSL-reserved
`true`/`false` and a reserved binder); see [raw log](stack-diagnostic.log).
It did not prove a theorem. No Lakefile or gate stack setting was changed.

## Lower-reduction certificate

[Proofs/Trial.lean](../../Proofs/Trial.lean) checks the actual compiled
whole V1 roots rather than a separately transcribed tail. The checked
frontend can copy the continuation into both arms of a launch-determined
branch, so a flat top-level node-list classifier would not describe
all actual IR paths. The checker follows both actual branch arms and
joins their phase states; per-node proofs reduce just the current
ordinary node's phase classification. The public path interpretation
proves every enumerated CTA path has the get-only loop, unconditional
grid site and separate store-bearing loop suffix, and proves the
existence of such a syntactic path. The actual original root is a
negative (mixed get/store loop); the structural checker gives no result
without the cooperative premise. The actual root specialization is
checked separately by `check_sources.py`.

The statements quantify the real compiled root's 15 payload types,
four rank/offset flag combinations, arbitrary ABI region names and
symbolic stride/expert/alignment/warp geometry. No whole-root `rfl'`,
native decision, trusted proof oracle, new semantic assumption or
runtime scheduling/completion claim is used. The required cooperative
launch premise is explicit; #184 still owns the execution/DRF/liveness
proof, NBI completion and host observation. The original body/ABI
correspondence and historical four exact bm refusals remain unchanged.

The standard-stack trial and full gate are separately checked on the
review head, with receipts in [draft #988](https://github.com/VeriInfra-Lab/VeriTile-2/pull/988).

## Standard-stack targeted build receipt

The source/proof commit `ffa05d6fb6d82465c86ba0b4d0f9dd737ebf9050`
was built using the ordinary Lake configuration:
`lake build bench.dist.moe.all_to_all_vdev_2d_offset.Kernels bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Trial`.
Exit 0 (3448/3448 jobs); Kernels rebuilt in 3638 s, the trial in 87 s.
All seven `#axiomsClean` checks passed with only
`propext`, `Quot.sound`, `Classical.choice`.
See [official build log](official-build.log),
[times and exit](official-build-times-exit.txt), and [SHA256SUMS](SHA256SUMS).

This evidence-only commit leaves the source, proof and gate commands
unchanged. It is not a substitute for the complete gate receipt.

The first full-gate attempt at `92b58d9d197ff2c0482eb6ddd74b24da8d3b0c9c`
reported the ledger regression `test_removed_row_and_unknown_value_fail`:
that test intentionally uses D2's existing `not started` value as the
mutation anchor, so the proposed draft-only ledger result/connection
promotion was premature. It was interrupted (exit 130, 41 recorded steps,
one recorded failure) before full completion; [partial
log](gate-first-interrupted.log). The draft now leaves those two ledger
classification fields and summary counts unchanged, records the new
structural evidence and A9 requirement in the notes, and leaves the
shared test untouched. Neither proof nor source nor gate command changed.

The displayed partial log strips trailing horizontal whitespace only; original log SHA256: `23643f8d9633401d934fa343670722e2dc15d4a44b49c2735b4b041fa9394898`.
