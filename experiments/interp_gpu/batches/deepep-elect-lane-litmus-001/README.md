# Which lane `elect.sync` elects (`deepep-elect-lane-litmus-001`)

Owner list 80 item 5, DL-152. `Scale.WarpOps.threadLaunch ℓ` reads `T.shuffle_elect(n)` with the elected lane `ℓ` as
a launch parameter, because the sources found do not say which lane is elected. K25/K26 as written broadcast from lane
0, which relies on lane 0 being elected; that reading is a candidate. This litmus records which lane the hardware
elects on one H800 with the pinned TileScale `9ba8a605` (`env: tilescale-deepep`, the version K25/K26 use).

## Tests

One H800 (`sm_90`), `mode: compare`, shared occupancy, untimed, 1 GiB free memory per GPU. Each test runs 32 fresh
launches in one process.

| Test | Kernel | Blocks × threads | Member masks |
| --- | --- | --- | --- |
| `shuffle_elect/n32_t128` | `if T.shuffle_elect(32): elected[bx, tx] = 1` | 16 × 128 | full (inside `cute::elect_one_sync`) |
| `shuffle_elect/n96_t384` | `T.shuffle_elect(96)`, the K26 form | 8 × 384 | full; warps 0, 3, 6, 9 elect |
| `shuffle_elect/n0_t256` | `T.shuffle_elect(0)` | 16 × 256 | full; warp 0 elects |
| `elect_sync/full` | inline PTX `elect.sync` | 16 × 256 | `0xffffffff` on every warp |
| `elect_sync/no_lane0` | inline PTX `elect.sync` | 16 × 256 | `0xfffffffe` on every warp |
| `elect_sync/mixed` | inline PTX `elect.sync` | 16 × 256 | warp `w` of block `b` uses entry `(w + b) mod 8` of `ffffffff, fffffffe, ffff0000, aaaaaaaa, 80000000, 0000ff00, 7ffffffe, 00010001` |

The `elect_sync` kernels reach the instruction through `T.import_source` and `T.call_extern` (`vt_elect_record` in
[harness.py](harness.py), the asm of `cute::elect_one_sync` with the mask as an operand). Lanes outside the mask skip
the instruction, so exactly the member lanes execute it. Each member lane records its predicate and the leader lane
the instruction returns; lanes outside the mask keep -1. The harness also logs the pinned `tl_shuffle_elect` and
`cute::elect_one_sync` templates with their SHA-256 to `stdout.log`.

## Judge and prediction

The prediction is **record**: the judge reports, per member mask, the histogram of elected lanes and whether the
elected lane was always the lowest member lane and always lane 0. It checks well-formedness only: exactly one elected
lane per participating warp (the DL-152 groups for `shuffle_elect`), no election in other warps, the leader equal on
all member lanes and equal to the elected lane, no write outside the mask, and the instruction or template present in
the generated CUDA. Classes: `recorded`, `malformed`, `unavailable`.

A result in which lane 0 (or the lowest member lane) is always elected is an observation on this GPU, driver and
compiler. It does not show that the lane is guaranteed; DL-152 stays a declared limit.

## Documentation text found

The PTX ISA manual text for `elect.sync` was not found in any pinned or vendored copy in this repository or in the
toolchain on the development host. The nearest vendored texts:

- CCCL `13.3.5` (`nvidia-cuda-cccl`), `cuda/__ptx/instructions/generated/elect_sync.h:7`: "`// elect.sync _|is_elected, membermask; // PTX ISA 80, SM_90`" (syntax only).
- CUTLASS `b2dd65dc` (TileLang `35850c0` `3rdparty/cutlass`), `include/cute/arch/cluster_sm90.hpp:179`: "Elect one thread in the warp. The elected thread gets its predicate set to true, all others obtain false."
- TileLang `35850c0`, `src/tl_templates/cuda/intrin.h:134`: "Elect exactly one lane in the warp to return true (typically lane 0), other lanes return false." This is TileLang, not TileScale `9ba8a605`, and "typically" is not a guarantee.

## Commands

```sh
PYTHONPATH=scripts python -m gpurun run experiments/interp_gpu/batches/deepep-elect-lane-litmus-001 --out <work>/results/deepep-elect-lane-litmus-001
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/deepep-elect-lane-litmus-001 <bundle>
python3 -B experiments/interp_gpu/batches/deepep-elect-lane-litmus-001/judge.py <bundle> --request-commit <40-hex>
python3 -B experiments/interp_gpu/batches/deepep-elect-lane-litmus-001/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-elect-lane-litmus-001 -p 'test_*.py'
```

No ledger or limits row changes until the result is judged.
