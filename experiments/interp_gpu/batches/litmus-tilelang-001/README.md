# `litmus-tilelang-001` (C-I5.3, Refs #281)

Protocol-1 single-GPU litmus batch for the 10 base TileLang S8.3 entries
(`TL-01`–`TL-10`) in
[LitmusTileLang.md](../../../../documents/dist/LitmusTileLang.md), judged under
the `#2289` offline litmus contract.

- **Environment:** `env: tilelang` (TileLang `35850c06875bcc84751417982bf7b4d662bafdbc`), 1 H800 (`sm_90`), `mode: compare`.
- **Companion multi-GPU batch:** [litmus-tilescale-001](../litmus-tilescale-001/README.md) (`env: tilescale`, 2 H800s, `mode: dist`).
- **Shared implementation:** [experiments/interp_gpu/litmus/tilelang/](../../litmus/tilelang/README.md).

## Rows (`TL-01`–`TL-10`)

Every row executes 64 fresh GPU trials and writes `outcomes` (`int32[64, width]`)
and `meta_counts` (`int32[2]`). The offline judge loads all allowed sets directly
from the SHA-256-pinned [LitmusTileLang.md](../../../../documents/dist/LitmusTileLang.md)
(zero hand-copied allowed sets):

- **DRF rows (`observed ⊆ allowed`; disallowed outcome ⇒ `MODEL_FINDING`, exit 1):**
  `TL-01` (`{42}`), `TL-04` (`{[11, 22, 33]}`), `TL-06` (`{[11, 21]}`),
  `TL-08` (`{12}`), `TL-10` (`{42}`).
- **UB / racing rows (`race, observations only`; full histogram recorded):**
  `TL-02`, `TL-03`, `TL-05`, `TL-07`, `TL-09`.

## Verification and offline judging

CPU-only self-test (no GPU required):

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/litmus-tilelang-001 -p 'test_*.py' -v
```

Offline judging (after GPU runs resume and produce `BUNDLE`):

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/litmus-tilelang-001 BUNDLE
python3 -B experiments/interp_gpu/batches/litmus-tilelang-001/judge.py BUNDLE --request-commit SHA
```

Empirical GPU observations only; no GPU request has been opened yet.
