# Family C2 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the C2 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv).

Every C2 task has a primary launch. `streamk_matmul` runs since #1395.
Its three launches run through an executor of the decoded `Reader.Program`
(`tests/interp/FamilyC2.lean`). Further schedules of `spinning_lock_reduction` are in
[schedules/](schedules/).

## Secondary entrypoints

- `chunk_gate_recurrence._bwd_recurrence` takes fresh, uninitialized `DI`
  and `DG` output buffers. The [kernel](../../../../bench/tritonbench_g/chunk_gate_recurrence/chunk_gate_recurrence.py#L49-L102)
  starts writing at chunk `NUM_BLOCK - 2` and never writes the final chunk.
  The [host](../../../../bench/tritonbench_g/chunk_gate_recurrence/chunk_gate_recurrence.py#L280-L298)
  clears those two slices after the launch. The [file runner](../../../../VeriTile/Interp/Run/FileProgram.lean#L705-L710)
  requires all pure output cells to be written. Treating the outputs as
  zero-filled inputs would change the launch contract. The forward spec
  is unaffected.
