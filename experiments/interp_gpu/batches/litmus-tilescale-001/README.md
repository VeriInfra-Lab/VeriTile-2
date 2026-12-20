# `litmus-tilescale-001` (C-I5.3, Refs #281)

Protocol-1 two-rank GPU litmus batch for the S8.3 TileScale entries runnable on
one NVLink pair in `env: tilescale` (`TS-01`, `TS-02`, `TS-04`–`TS-10` from
[LitmusTileLang.md](../../../../documents/dist/LitmusTileLang.md)), judged under
the `#2289` offline litmus contract.

- **Environment:** `env: tilescale` (TileScale `71e71457d40ed6e6a2dad297936bfdbff21d104b`), 2 H800s (`sm_90`, 1 NVLink pair), `mode: dist`, `launcher: tilescale-a07`.
- **Companion single-GPU batch:** [litmus-tilelang-001](../litmus-tilelang-001/README.md) (`env: tilelang`, 1 H800, `mode: compare`).
- **Shared implementation:** [experiments/interp_gpu/litmus/tilelang/](../../litmus/tilelang/README.md).

## Rows covered and deferral boundary

Each runnable row executes 3 fresh 2-rank repeats × 32 synchronized trials
(96 trials total) and verifies all 15 installed TileScale modules against
[modules.json](modules.json) before initializing `torch.distributed` or
compiling:

- **DRF rows (`observed ⊆ allowed`; disallowed outcome ⇒ `MODEL_FINDING`, exit 1):**
  - `TS-01` (`{42}`, A8 P-ATOM + NVLink required)
  - `TS-04` (`{[77, 42]}`, both ranks observed; uses the `71e7145` intra-node
    symmetric release+acquire barrier `T.barrier_blocks` + `T.fence_sys()` +
    `T.sync_threads()` because `71e7145` disables NVSHMEM per `E-TS1` and
    `T.barrier_blocks` omits an exit acquire fence per `E-TS8`)
  - `TS-07` (`{42}`, A8 P-ATOM + NVLink required)
  - `TS-09` (`{12}`, A8 P-ATOM + NVLink required)
- **UB / racing rows (`race, observations only`; full histogram recorded):**
  `TS-02`, `TS-05`, `TS-06`, `TS-08`, `TS-10`.
- **Deferred row (`TS-03`, Mark `D2`):** excluded from this 2-GPU batch because
  it requires 3 ranks and NVSHMEM `put`/`quiet`/signal semantics (exceeds the
  Protocol-1 2-GPU pair default in
  [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md),
  TileScale `71e7145` disables NVSHMEM per `E-TS1`, and
  `scripts/gpurun/dist.py` has no 3-rank NVSHMEM TileScale launcher on `main`).
  Its kernel factory and D2 judge logic remain tested in
  [experiments/interp_gpu/litmus/tilelang/](../../litmus/tilelang/README.md).

## Launcher note

On `main`, `scripts/gpurun/dist.py` exposes `tilescale-a07` as the two-rank
`env: tilescale` launcher (running `torch.distributed.run --standalone
--nproc-per-node=2` with `TILELANG_USE_DISTRIBUTED=1` and NVSHMEM unset). This
batch reuses `tilescale-a07` with its pinned `host` hashes so `batch.json`
passes `gpurun` validation cleanly without modifying `scripts/gpurun/`.

## Verification and offline judging

CPU-only self-test (no GPU required):

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/litmus-tilescale-001 -p 'test_*.py' -v
```

Offline judging (after GPU runs resume and produce `BUNDLE`):

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/litmus-tilescale-001 BUNDLE
python3 -B experiments/interp_gpu/batches/litmus-tilescale-001/judge.py BUNDLE --request-commit SHA
```

Empirical GPU observations only; no GPU request has been opened yet.
