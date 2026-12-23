# Limits register

These entries record model limitations under [#1709](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1709). They make no claim of a source defect. IDs follow the [coordinator's table](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1).

| ID | Limitation | Class | Rows | State |
|---|---|---|---|---|
| DL-90 | In `k20_repaired_full_s7`, the intra-node stage runs every outer step on the `num_sms = -1` reader grid (matching `RS:612` structurally only at `n == nnodes - 1`) and shares one agent `cta ⟨q, [0]⟩` between the sender and reader CTA 0; per-CTA BF16 output equality holds for every `SmsMode` (`rs612_output_eq_t06_readers`). | B (stated) | K20 | declared, #2666 |

## DL-90 · T08 intra-node `RS:612` reader grid and shared CTA-0 agent

In [Proofs/K20Repaired.lean](../bench/dist/tutorials/T08/Proofs/K20Repaired.lean), `k20_repaired_full_s7` models all `N` outer intra-node iterations `step : Fin N` (`RS:573–579 → RS:608 → RS:609 → RS:612`) on `T06.Nodes.Grid.launch L N` (using `T06.Nodes.Readers`). Two structural differences separate that intra-node reader stage from `RS:612–613` in [reduce_scatter_mesh_fixed.py](../bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py):

1. **Grid size on non-final outer steps (`D1`):** `RS:612–613` passes `num_sms = -1` only on the final step `n == nnodes - 1`; on non-final steps `0 ≤ n < nnodes - 1`, it passes `num_sms = num_reduction_sms` (default `15` at `RS:149`), launching `15` non-TMA CTAs instead of `16`, or TMA `256×128` (`num_warps = 8`, capped persistent grid) instead of `256×64` (`num_warps = 4`). `k20_repaired_full_s7` uses the `num_sms = -1` reader grid for all `N` steps.
2. **Shared CTA-0 agent across sender and reader (`D3`):** `T06.Nodes.Grid` uses one agent `cta ⟨q, [0]⟩` for both the sender and reader CTA 0, whereas in the source `RS:612` runs as a separate launch on `reduction_stream` after `RS:608` and the `RS:609` stream join.

[Proofs/RingReduceLink.lean](../bench/dist/tutorials/T08/Proofs/RingReduceLink.lean) audits both differences against pinned `RS:608–613` and `RS:638–790`:
- At `n == nnodes - 1` (`SmsMode.unbounded`), `rs612_unbounded_numReaders_eq_t06`, `rs612_unbounded_owner_eq_t06`, `rs612_unbounded_reads_relabel`, `rs612_unbounded_writes_relabel`, `rs612_unbounded_actor_relabel`, and `rs612_unbounded_readerValues_eq_t06` prove exact structural and BF16 equivalence to `T06.Nodes.Readers` under `transposeRank` and `"scatter" ↦ "p2p"`, `"rs_out" ↦ "output"`.
- For every `SmsMode` (`unbounded` and `capped sms` for all `0 < sms`, both TMA and non-TMA), `rs612_output_eq_t06_readers` proves exact cell-by-cell BF16 output equality with `T06.Nodes.Readers`, and `rs612_launch_implements_all` proves DRF and completion on the standalone concurrent reader launch `rs612ReaderLaunch` (`reach := .global`).
