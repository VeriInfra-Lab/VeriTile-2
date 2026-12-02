# Family A1 Unsupported Tasks

Family A1 (`experiments/interp_gpu/specs/ASSIGNMENT.tsv`) contains 26 tasks.
24 tasks have runnable specs in this directory (`experiments/interp_gpu/specs/A1/*.json`).
The remaining 2 tasks are genuinely non-interpretable under the current interpreter
and reflection implementation and are recorded here instead of being vendored:

| Task | Reason |
| --- | --- |
| `multinomial_sampling` | Uses `tl.cumsum` (`QOp.scan`) and `tl.argmax` (`QOp.argMaxInt`); `VeriTile.Interp.Binary64.algebra` leaves `scan` unimplemented (`none`). |
| `mul_exponent_compensator` | `reflect_kernel` rejects `2.0 ** (127 - 15)` with `reflect_kernel: non-rational literal 2 ^ 112` because `VeriTile.Interp.Reflect.toRat` does not fold `HPow.hPow` on real literals. |
