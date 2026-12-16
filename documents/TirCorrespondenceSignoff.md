# TIR correspondence of the sequential GEMM (A3.9, #91)

The user signed this statement on 2026-12-10 (see [Signature](#signature)). It
is a finite structural observation made by
[`tir_correspondence.py`](../scripts/tilelang/tir_correspondence.py) on one
committed fixture. It contains no Lean theorem and freezes no row of the frozen
tables. The comparer, exporter and fixture were merged by PR #1379 in merge
commit `e1ff76d32da6887622581582706f1d68b77dc6cd`.

## Statement

> At TileLang `35850c06875bcc84751417982bf7b4d662bafdbc` (TVM `0215a96cba91eabac903afa4ec1e42c99257e4c3`), for `examples/gemm/example_gemm.py::matmul` (source sha256 `25d16f182bbe21d2cd0ea0edd9541b811120cba609c4d2c3aa4e800e8c946a99`), instantiated at M/N/K = 81/65/37 and block_M/N/K = 16/32/8 (source-default dtypes fp16 inputs and fp32 accumulation; **dtypes are not compared**), the committed fixture `scripts/tilelang/fixtures/sequential_gemm.json` (sha256 `d1865cb254a8d119ffdf650e7728dd6eed1781c1beb25f415afc1be6b4ffd431`) and the public Lean `Program.bind` of pinned root 8, read through the comparer's model, agree on launch extents, buffer names/scopes/shapes, the ordered nested operator tree and every operand's region start index as an affine form in blockIdx.x/y and the loop counter. The fixture equals a fresh pre-`LowerTileOp` `get_tir` export at these pins; that equality is checked only in live mode (see below), not by the gate.
>
> **Comparer model (supplied by the comparer, not by the Lean term):** the GEMM scalar slots, namely transpose flags, policy, clear_accum, mbar and C_row/C_col as defaults and M/N/K read from the operand buffer shapes; `T.ceildiv` evaluation for grid and loop extents; global M/N/K extents taken from the artifact's dimension values; `T.clear` as a fill with 0.0; the scope names, with `T.alloc_shared` → `shared.dyn`, `T.alloc_fragment` → `local.fragment`, `T.alloc_local` → `local`, and `T.empty` and annotated parameters → `global`; `threads=n` read as threadIdx (n, 1, 1), with n = 128 when absent; kernel binders mapped in grid order to blockIdx.x/y/z; and zero starts in every dimension for a whole-buffer operand.
>
> **Excluded:** random-number semantics; dtype-only differences; tensor element values and numerical results; region extents and access modes; buffer strides, element offsets, alignment and other buffer fields; and scheduling annotations, meaning loop annotations (including num_stages), T.Pipelined versus T.serial, block reads/writes and attributes other than tl.launch_threads, and function attributes.

- **Merge commit:** `e1ff76d32da6887622581582706f1d68b77dc6cd`.
- **Free parameters:** none. All six numeric inputs are fixed. A, B and C are
  tensor placeholders whose contents are unconstrained, and their dtypes are not
  compared. bx, by and k are bound indices.

## Two checks

- *Offline, run by the gate:* `python3 -B scripts/tilelang/tir_correspondence.py --check`
  and `python3 -B -m unittest scripts.tilelang.test_tir_correspondence` in
  [`local_gate.sh`](../scripts/local_gate.sh). The committed fixture agrees with
  the Lean `Program.bind` through the comparer's model. Since the signature,
  `--check` also fails unless the fixture's sha256 equals
  `FIXTURE_SHA256` in `tir_correspondence.py`, the digest in the statement.
- *Live only, not run by the gate:* `--checkout <pinned build>`. The committed
  fixture equals a fresh `get_tir` export.

## Signature

The user signed the statement above on 2026-12-10 (owner decisions of
2026-12-10, item 9.16: option (a), with three conditions). The conditions and
how each was met:

1. *The merge commit in the signed statement is `e1ff76d32`.* It is recorded
   above.
2. *Before the sign commit, someone other than the author reruns the live suite
   at `e1ff76d32`.* A coordinator sub-agent that did not write PR #1379 ran it
   on 2026-12-10 between 13:43 and 13:45 UTC, in a detached worktree at
   `e1ff76d32da6887622581582706f1d68b77dc6cd` after
   `lake build tests.lean.TileLangPinnedRoots VeriTile.TileLang.DSL.Params`
   (exit 0). The TileLang checkout was a clean source build at
   `35850c06875bcc84751417982bf7b4d662bafdbc` with `3rdparty/tvm` at
   `0215a96cba91eabac903afa4ec1e42c99257e4c3`, built CPU-only
   (`USE_CUDA=OFF`, `USE_LLVM=OFF`). Versions: Python 3.11.17,
   apache-tvm-ffi 0.1.12, torch 2.15.0, GCC 11.4.0, CMake 4.5.1, Ninja 1.13.2,
   Lean 4.29.0 (`leanprover/lean4:v4.29.0`). Commands, from the repository root
   with `$TILELANG` the checkout:
   - `python -B scripts/tilelang/test_tir_correspondence.py --checkout "$TILELANG" -v`:
     exit 0, `Ran 9 tests in 84.403s, OK`, none skipped (both live-only tests,
     `test_second_instantiation` and `test_live_transpose_slot`, ran);
   - `python -B scripts/tilelang/export_tir.py --checkout "$TILELANG" --fixture --output regenerated.json`:
     exit 0; `cmp` with the committed fixture: exit 0, both sha256
     `d1865cb254a8d119ffdf650e7728dd6eed1781c1beb25f415afc1be6b4ffd431`;
   - `python -B scripts/tilelang/tir_correspondence.py --checkout "$TILELANG"`:
     exit 0.
   Both trees were clean after the run.
3. *The gate pins the fixture's sha256.* `FIXTURE_SHA256` in
   `tir_correspondence.py` holds the digest of the statement, and every run on
   the committed fixture, including the gate's `--check`, exits 1 when the
   fixture's bytes have another digest. Mutation: one trailing space appended
   to the fixture, which the structural comparison alone accepts, made
   `--check` exit 1 naming both digests; the fixture was restored with `cp`
   and confirmed with `cmp`.

Recomputed at the sign commit's parent: `export_tir.PIN`, `export_tir.TVM_PIN`
and `export_tir.GEMM_SHA256` equal the statement's pins and source digest (the
source digest also equals `git show 35850c06:examples/gemm/example_gemm.py |
sha256sum`); the committed fixture has sha256 `d1865cb2…d4ffd431`, dimensions
81/65/37, bindings 16/32/8 and function `matmul`; `scripts/tilelang/` and
`tests/lean/TileLangPinnedRoots.lean` are unchanged since `e1ff76d32` except
the seven added lines of the pin in `tir_correspondence.py`; and
`tir_correspondence.py --check` exits 0. No value differs from the package.
