# Two cross-rank notification litmus tests

The [request](../../batches/dist-litmus-001/batch.json) launches the existing
S8 kernels directly. Each fresh two-rank run zeros the symmetric queue and
signal. Rank 0 stores 42 to rank 1 and notifies it without an extra fence.
Rank 1 waits, consumes the token and saves the queue word. Only rank 1's
output is observed. Rank 0 retains the int32 sentinel.

| S8 test | Python source | Acquire scope | C-I2 final values | S8 classification |
| --- | --- | --- | --- | --- |
| LIT-b01 | [system](../../../../tests/dist_litmus/b01_notify_wait_system.py) | system | {42} | Ordered under the documented platform assumptions |
| LIT-b02 | [device](../../../../tests/dist_litmus/b02_notify_wait_device_scope_two_ranks.py) | GPU | {42} | Cross-rank race, no hardware verdict |

See [the S8 results](../../../../documents/dist/LitmusResults.md) and
[the executable cuts](../../../../tests/lean/Dist/Litmus.lean). The quoted
bodies are checked against the two original Python ASTs. [Kernels.lean](Kernels.lean)
runs the unreduced explorer on those S8 cuts separately and checks the
race classification. This is a manual pairing of source and model. The raw
singleton projection of b02 gives no restriction on GPU behavior.

From the repository root run `python3 -B experiments/interp_gpu/litmus/triton_dist/test_litmus.py`,
`lake build tests.lean.Dist.Litmus`, then
`lake env lean experiments/interp_gpu/litmus/triton_dist/Kernels.lean`.
The CPU harness test mocks both ranks and checks initialization, dispatch
and cleanup. Actual execution requires the pinned triton-dist environment,
two intra-node GPUs and A8 P-ATOM in both directions. No GPU result is
claimed here.
