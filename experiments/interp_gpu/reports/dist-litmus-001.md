# Cross-rank notification observations

The [request](../batches/dist-litmus-001/batch.json) records rank 1 only. Rank 0 must keep its sentinel. The [Lean guards](../litmus/triton_dist/Kernels.lean) check both projections and classify the device-scope race separately.

Awaiting the two-rank GPU bundle.

| Test | C-I2 projection | Observed on rank 1 (value × count) | Verdict |
| --- | --- | --- | --- |
| LIT-b01 | {42} | pending | pending |
| LIT-b02 | {42} | pending | race, observations only |

The system-scope case checks observed ⊆ allowed under A8. An allowed value need not be observed. A value outside the set requires model review. The racing case has no hardware conformance verdict.

Run on the development host after checking the platform. Exit 1 flags a model mismatch. Exit 2 means invalid evidence.

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/dist-litmus-001 BUNDLE
python3 scripts/interp/litmus_check.py BUNDLE --request-commit SHA
```
