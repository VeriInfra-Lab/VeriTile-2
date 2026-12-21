# TileLang and TileScale GPU litmus suite (C-I5.3, Refs #281)

This directory implements runnable GPU litmus kernels, Protocol-1 harnesses, and
offline histogram/verdict judging for the 20 S8.3 litmus entries in
[LitmusTileLang.md](../../../../documents/dist/LitmusTileLang.md)
(`TL-01`–`TL-10` for base TileLang `35850c06` and `TS-01`–`TS-10` for TileScale
`71e71457`), following the `#2289` (`scripts/interp/litmus_check.py`) judging
contract.

## Source pinning (zero hand-copied allowed sets)

[table.py](table.py) pins both
[LitmusTileLang.md](../../../../documents/dist/LitmusTileLang.md) and
[LitmusTileLang.lean](../../../../tests/lean/dist/LitmusTileLang.lean) by
SHA-256 and parses every row's allowed outcome set, mark, A8 requirement,
classification (`drf`, `ub`, or `d2_split`), and `#axiomsClean` Lean theorem
list directly at load time.

## Batch split (`GpuExchangeProtocol.md §9`)

Base TileLang (`35850c06`) and TileScale (`71e71457`) both provide the
`tilelang` Python import name and occupy separate environments (`env: tilelang`
vs `env: tilescale`), so Protocol-1 requires two batches:

| Batch | Environment | Mode / GPUs | Rows covered | Notes |
| --- | --- | --- | --- | --- |
| [`litmus-tilelang-001`](../../batches/litmus-tilelang-001/batch.json) | `tilelang` (`35850c0`) | `compare`, 1 GPU | `TL-01`–`TL-10` (all 10) | 64 fresh trials per row; offline judge checks `observed ⊆ allowed` on DRF rows (`TL-01`, `TL-04`, `TL-06`, `TL-08`, `TL-10`) and records histograms on UB rows (`TL-02`, `TL-03`, `TL-05`, `TL-07`, `TL-09`). |
| [`litmus-tilescale-001`](../../batches/litmus-tilescale-001/batch.json) | `tilescale` (`71e7145`) | `dist`, 2 GPUs | `TS-01`, `TS-02`, `TS-04`–`TS-10` (9 of 10) | Superseded by `litmus-tilescale-002` (#2507). On `#2471` (`56c600537`), `TS-09` failed compile (`atom_add() got an unexpected keyword argument 'dst_pe'`), while DRF rows `TS-01`, `TS-04`, and `TS-07` passed 96/96 trials. |
| [`litmus-tilescale-002`](../../batches/litmus-tilescale-002/batch.json) | `tilescale` (`71e7145`) | `dist`, 2 GPUs | `TS-01`, `TS-02`, `TS-04`–`TS-10` (9 of 10) | Supersedes `litmus-tilescale-001` (#2507). Fixes only `TS-09` using TileScale `71e7145`'s peer-mapped `tilelang.tensor(..., return_peers=True)` view with `T.atom_add(acc[0], delta, scope="sys", sem="acq_rel")` (no `dst_pe`); all other rows stay byte-identical to `-001`, `TS-03` remains deferred. |

## Deferred row: `TS-03`

`TS-03` (`D2`: `.global` allows `{42}`, `.ownRank` is UB) requires 3 ranks
(`ranks 0, 1, 2`) and NVSHMEM `put`/`quiet`/signal semantics. Its kernel factory
(`build_ts03` in [tilescale_kernels.py](tilescale_kernels.py)) and D2 judge logic
(`evaluate_row(..., d2_reach=...)` in [judge.py](judge.py)) are implemented and
unit-tested, while `TS-03` is explicitly excluded from the 2-GPU
`litmus-tilescale-001` / `litmus-tilescale-002` batches pending a >2-GPU owner
exception and a multi-rank NVSHMEM-capable TileScale launcher in
`scripts/gpurun/dist.py`.

## Commands (development host, CPU-only)

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/litmus/tilelang -p 'test_*.py' -v
python3 -B -m unittest discover -s experiments/interp_gpu/batches/litmus-tilelang-001 -p 'test_*.py' -v
python3 -B -m unittest discover -s experiments/interp_gpu/batches/litmus-tilescale-001 -p 'test_*.py' -v
python3 -B -m unittest discover -s experiments/interp_gpu/batches/litmus-tilescale-002 -p 'test_*.py' -v
```

Offline judging once GPU result bundles are produced:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/litmus-tilelang-001 BUNDLE
python3 -B experiments/interp_gpu/batches/litmus-tilelang-001/judge.py BUNDLE --request-commit SHA

PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/litmus-tilescale-002 BUNDLE
python3 -B experiments/interp_gpu/batches/litmus-tilescale-002/judge.py BUNDLE --request-commit SHA
```

No GPU results are claimed here; GPU runs remain paused.
