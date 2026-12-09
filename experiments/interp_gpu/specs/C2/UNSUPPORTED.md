# Family C2 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the C2 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv).

| Task | Reason |
| --- | --- |
| `streamk_matmul` | The host `matmul._call` makes three dependent launches (`first_wave`, `reduce_streamk`, `full_tiles`); `first_wave` loops with `while start_iter < last_iter`, and `reduce_streamk` merges the partial tiles into C with `tl.atomic_add`. Their pinned Lean mirrors (`TileChecked.first_waveSource`, `reduce_streamkSource`, `full_tilesSource` in `bench/tritonbench_g/streamk_matmul/Kernels.lean`) are `PastedControlFunctions.Invocation` values that `SourceAdapter.decodeSources` turns into a `Reader.Program`, not `ComputeKernel`s, so `reflect_kernel` and the `veritile-run` file executor cannot run them. The vendored files contain no executor for a decoded `Reader.Program`. The event semantics `Source.call` in `Proofs/Sources/SourceDefinitions.lean` is a separate model, and its correspondence to the pinned source lives in proofs that are not vendored. A single-schedule spec therefore needs a `Reader.Program` executor. Flagged for the concurrent line (stream-K partial-tile `atomic_add` reduction). |
