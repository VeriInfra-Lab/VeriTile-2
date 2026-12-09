# D2 cw stop checkpoint — 2026-12-08

**Draft / NOT a successful proof / NOT a complete gate receipt.**

The trial is the owner's exact (b′) repair, not option (e). Main at start:
`f9b9809a5db0b30a18465d1222c27d82e307cd97`, including A14 registration
[#1235](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1235).
The source integration is `8f039da3d`; the distinctly committed
whitespace-only comparison fix plus swapped-constexpr rejection is
`0e78797f7b88112adfe880571404c7dae7430b1d`.
No signed registry entry was edited by this draft.

| Command | Exit / result |
| --- | --- |
| `lake build bench.dist.moe.all_to_all_vdev_2d_offset.Kernels` | 0; 3447/3447 completed; final module 3539 s |
| `python3 -B bench/dist/moe/all_to_all_vdev_2d_offset/check_sources.py` | 0; exact original, cw and historical bm bodies/ABI; 21 mutation rejections |
| Same command with `--elaboration` | 0; 17 elaborating cases, all 4 historical bm exact rejection cases |
| `lake build bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Trial` | 1; Lean exit 134 after 139 s: `Stack overflow detected. Aborting.` |
| Complete gate | **NOT RUN** after the stop condition |

The verbatim trial file is intentionally stored as
[`Trial.lean.in`](Trial.lean.in), not an active compiled Lean proof.
It attempts to check the structural CTA-phase shape of the actual BF16
original/cw body with symbolic launch geometry and route flags, using
`rfl'`. The trial aborted before any proof result; the error is not a
mathematical counterexample. To reproduce exactly on the above commit in a
scratch checkout, copy this file to
`bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/Trial.lean`, then use the
trial-build command in the table. Do not rerun or revise the trial without
the coordinator/owner's next disposition.

The four original logs are archived: [Kernels](kernel.log), [static](static.log),
[elaboration](elab.log), [trial](trial.log), plus [SHA256SUMS](SHA256SUMS).
The repair and proof route remain stopped per
[decision cw](https://github.com/VeriInfra-Lab/VeriTile-2/issues/183#issuecomment-7456540966)
and the [non-format failure report](https://github.com/VeriInfra-Lab/VeriTile-2/issues/183#issuecomment-7510686655).
The earlier [option (e) draft](https://github.com/VeriInfra-Lab/VeriTile-2/issues/183#issuecomment-7474827746)
is for coordinator/owner disposition only, not a registered assumption.
This checkpoint is pushed per the owner's
[2026-12-08 handover rule](https://github.com/VeriInfra-Lab/VeriTile-2/issues/183#issuecomment-7509985469).

The handover-only commit adds this evidence, updates REPORT/ledger and
attribution text (including normalizing the `Kernels.lean` Changes
comment to the registered header convention). No executable source or
proof logic is changed after the exact checked head. The documentation
and ledger-summary checks passed; no trial rerun or full gate was attempted.

The subsequent owner [c1 decision](https://github.com/VeriInfra-Lab/VeriTile-2/issues/183#issuecomment-7513282102) authorizes a lower-reduction trial of the same root. See [the c1 checkpoint](../cw-c1/README.md). This archived failure remains unchanged.
