# A5 (a) affected kernels: add K22, K24 and K27 (signed)

SIGNED by the owner on 2026-12-25 (owner list 81 item 9: "#2881（A5 (a) 扩到 K22/K24/K27）：[签]"). Owner list 80 item 3 chose (a): widen the affected-kernel list of A5 (a)
`tilescale_barrier_orders_memory` to K22, K24 and K27, with a one-page before/after for
pre-review and signature. Base: `fork/main` `4f887a0fd6efca254ae8e69324f02a35e54af1cc`.
The signing commit applies the three registry blocks of section 3 verbatim and the DL-24 ledger cell.
The `Assumptions.lean` list and the label test need a Lean build and follow in a separate change.

## 1. What changes and what does not

- **Statement: unchanged.** A5's Statement already covers "kernel code of TileScale" and
  names no kernel. Its SHA-256 stays `95f947c3372feb8bc04743055449651904f135f3d900fedf9e38b8aae244f59f`
  (`scripts/check_registry_affected_kernels.py`).
- **Changed:** the A5 `Affected kernels` cell, the `Status` cell (one sentence), and one new row
  `DL` in the `ID:line` table of §7. The Lean metadata list and the DL-24 ledger row follow.
- **Frozen rows: none change.** `FrozenStatements.tsv` has no row that names A5.
  `FrozenDefinitions.tsv` has no entry for `Assumption.tilescale_barrier_orders_memory` or for the
  metadata `VeriTile.Dist.tilescale_barrier_orders_memory`. No landed theorem cites A5 (DL-24: unused).
- **Clauses (b) and (c): unchanged.** This draft adds only clause (a) sites.

## 2. Evidence for each added kernel

The #2807 review ([comment 8021707373](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2807#issuecomment-8021707373),
blocking item 1) found that at TileScale `9ba8a605` the order at `DD:87`, `DD:114` and `DC:237`
rests on A5 (a), not on D8. It also found that K22, K24 and K27 have the same plain `T.sync_threads()`
and are not in the list. The draft takes the line ids from applying the three project patches to
the vendored pinned sources (`bench/tilelang/deepep_v1/intranode/`), and checks them against the
`patchedLines` tables of the quoted references.

| Kernel | Site (patched line) | Patch and reference | Why A5 (a) |
| --- | --- | --- | --- |
| K22 `get_dispatch_layout_main` | patched `get_dispatch_layout.py` lines 103 and 149. Each is inserted directly before a reader guard: pin `DL:103` (`if expert_begin_idx + tx < expert_end_idx:`) and pin `DL:147` (`if rank_begin_idx + tx < rank_end_idx:`) | `bench/tilelang/deepep_v1_combine/layout-explicit-barriers.patch`. `DL85Insertion.patchedProgram`, which is `dl85Insert` under `DL85CompilerBarrier` (DL-85, #2804 F12) | Plain `T.sync_threads()` in TileScale `9ba8a605` code, read by the F5 cut (`SyncCut.lean`) |
| K24 `cached_notify_dispatch_main` | patched `dispatch.py` line 221, after the exit acquire that follows `DD:208` (patched 217–220) | `bench/tilelang/deepep_v1/notify-barrier-acquire.patch`, hunks 3–4. `References/CachedNotifyDispatchPatched.lean`, `patchedLines` `(221, "T.sync_threads()")` | as K22. The unpatched K24 (`DD:192–210`) has no `T.sync_threads` |
| K27 `cached_notify_combine_main` | patched `combine.py` line 43, after the exit acquire that follows `DC:39` (patched 40–42) | `bench/tilelang/deepep_v1_combine/notify-combine-barrier-acquire.patch`. `References/CachedNotifyCombinePatched.lean`, `patchedLines` `(43, "T.sync_threads()")` | as K22. The unpatched K27 (`DC:25–69`) has none |
| K23 (already listed) | patched `dispatch.py` lines 74 and 107 (new). `DD:87` and `DD:114` move to patched lines 91 and 122 | `notify-barrier-acquire.patch`, hunks 1–2. `References/NotifyDispatchPatched.lean`, `patchedLines` 74 and 107 | as K22 |

The #2807 note grouped "patched 74/107/221" under K24 and K27. Lines 74 and 107 belong to K23's
repaired variant (`notify_dispatch_main`), and K24 has only line 221. The draft lists them by kernel.

## 3. Before and after

**`documents/dist/PrimitiveSources.md` §7, `ID:line` table (after the `DC` row): one row added**

```text
| DL | `TS9:examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py` |
```

**A5 `Affected kernels` cell (line 1619), before (verbatim):**

```text
DeepEP version 1 port only. (a) K23 `notify_dispatch_main`, `DD:87` and `DD:114`; K28 `combine_main`, `DC:237` (receiver). (b) K25 `dispatch_main`, `DD:410`, `DD:461`, `DD:509`; K26 `cached_dispatch_main`, `DD:652`, `DD:703`, `DD:738`; K28, `DC:216`. (c) K25, `DD:317` and `DD:339`; K26, `DD:587` and `DD:608`; K28, `DC:180`, `DC:289`, `DC:348`. These are all calls of `T.sync_threads` and `T.sync_warp` in the directory (text search). No kernel of Triton-distributed: its `__syncthreads` is read by D8
```

**After:**

```text
DeepEP version 1 port only. (a) K22 `get_dispatch_layout_main`, the two calls that the DL-85 insertion adds (`layout-explicit-barriers.patch`, patched lines 103 and 149 of `get_dispatch_layout.py`, directly before the reader guards `DL:103` and `DL:147`); K23 `notify_dispatch_main`, `DD:87` and `DD:114`, and in its repaired variant (`notify-barrier-acquire.patch`) the calls at patched lines 74 and 107 of `dispatch.py`; K24 `cached_notify_dispatch_main`, repaired variant only, patched line 221 of `dispatch.py` (`notify-barrier-acquire.patch`); K27 `cached_notify_combine_main`, repaired variant only, patched line 43 of `combine.py` (`notify-combine-barrier-acquire.patch`); K28 `combine_main`, `DC:237` (receiver). (b) K25 `dispatch_main`, `DD:410`, `DD:461`, `DD:509`; K26 `cached_dispatch_main`, `DD:652`, `DD:703`, `DD:738`; K28, `DC:216`. (c) K25, `DD:317` and `DD:339`; K26, `DD:587` and `DD:608`; K28, `DC:180`, `DC:289`, `DC:348`. At the pin these are all calls of `T.sync_threads` and `T.sync_warp` in the directory (text search); the calls of K22, K24 and K27 and the patched-line calls of K23 exist only in the project's patched variants. No kernel of Triton-distributed: its `__syncthreads` is read by D8
```

**A5 `Status` cell: one sentence appended before the closing `|`:**

```text
Affected kernels of clause (a) widened to K22, K24 and K27 by the owner's decision of 2026-12-24 (owner list 80 item 3 (a)); the Statement is unchanged.
```

**Follow-up edits after signature (no signed text):**

- `VeriTile/Dist/Assumptions.lean`, `tilescale_barrier_orders_memory`:
  `["K23", "K25", "K26", "K28"]` becomes `["K22", "K23", "K24", "K25", "K26", "K27", "K28"]`.
  This is a Lean change and needs a build. The definition is not frozen.
- `scripts/test_trust_kernel_labels.py`: the same row of `EXPECTED`. The label count goes from 51 to 54.
- `documents/TargetLedger.md` DL-24 table, A5 row: the cell "K23, K25, K26, K28" becomes
  "K22, K23, K24, K25, K26, K27, K28". The class stays "unused", so the counts do not change.

## 4. What this does not do

- It proves nothing and changes no ledger result. No K22, K24 or K27 theorem declares A5 today.
  Any theorem later built on the F5 cut at these sites must declare A5 (a), as DL-110 says.
- For K22, A5 (a) covers only the explicit `T.sync_threads()` of the DL-85 insertion. Whether the
  lowering inserts the barrier at all is still the named premise `DL85CompilerBarrier` (DL-85).
  The compiler-inserted `__syncthreads()` in generated CUDA is the CUDA intrinsic, read by D8.
  If owner list 80 item 4 adds a third insertion (`RankClearBarrier`) as a TileScale statement, it
  needs one more site in this cell.
- It does not change who takes part or the phase counting (A5 Statement; review items 3 and F7b/F7c).
