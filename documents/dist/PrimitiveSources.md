# Documentation sources of the distributed primitives

Status: revision of ticket S2.2 that applies the user's decisions of
2026-11-12 (section 9). Ticket S2.7 adds the six readings that the user decided
on 2026-11-13 to register as named assumptions (A3 to A8 of section 7; section
9, "Decisions of 2026-11-13") and applies the user's decisions of 2026-11-21
(section 9, "Decisions of 2026-11-21": D8, A9, A10 and the present form of
A5). The user has not reviewed this revision. Sources were
read on 2026-11-11; NVSHMEM archive passages and the S6.8 additions were
rechecked on 2026-11-13; the passages that A3 to A8 cite were read on
2026-11-17, those of D8, A9 and A10 on 2026-11-21. Nothing here is a proved result; the table fixes what the
semantics of `VeriTile/Dist/` may assume about each primitive.

The table has one row per primitive of Triton-distributed (`dl.*`,
`libshmem_device.*`, `language_extra`) and of TileScale, and one row for each
further name that the decision on the extent adds (section 5.7). A row gives
the pattern, the documented guarantee, the citation and the treatment. The
Lean instance table of ticket S2.6 refers to a row by section and primitive
name.

## 1. Rules

**What counts as a source** (hard constraints of the map):

- Front-end documentation: Triton, TileLang, Triton-distributed, TileScale.
- The CUDA C++ memory model: `cuda::thread_scope_*` and the libcu++ atomics.
- The NVSHMEM API documentation.
- The CUDA Programming Guide, for the CUDA C++ constructs that the front ends
  expose (user's decision of 2026-11-21). It is above PTX. Its limit: only
  sentences about the CUDA C++ language level are used, and nothing that it
  says about instructions.

Nothing at or below PTX is cited. A guarantee that the documentation does not
state does not hold. A source file of a front end is used for three things
only: that a name exists, with its parameters and their default values; which
documented routine a binding names; and the docstrings it carries.

**Docstrings** (decision of 2026-11-12). A docstring in the pinned source
counts as front-end documentation of lower rank. A row may rest on one. Such a
row cites it as "docstring at the pinned commit" and gets only what the
docstring states. Where a docstring and a documentation page disagree, the
page governs. A docstring that explains a primitive by an instruction at or
below PTX gives the row nothing.

**Pins.** Triton-distributed `7908e4e` (full hash
`7908e4ea9010bb2238f9f05b28c904fd4b71c60a`); TileScale `71e7145` (full hash
`71e71457d40ed6e6a2dad297936bfdbff21d104b`); Triton `v3.5.1` (commit
`0add68262ab0a2e33b84524346cb27cbb2787356`). Triton-distributed at its pin
bundles Triton at another commit, `f797708`; the `atomic_add` passage has
the same text at both (E-TR1). The additional base-atomic inventory in
section 7 uses the `v3.5.1` pin only. The DeepEP version 1 port is
read at TileScale `9ba8a605` (full hash
`9ba8a605d347f600a95d0275e2639cb00122c084`, branch `wt/deepep-internode`),
directory `examples/distributed/deepseek_deepep/intranode/`. A3 to A8, A10 and A11 of
section 7 and the earlier evidence (E-TS15 to E-TS19) cite that commit; every row of
section 5.5 is at `71e7145`, and A10 says how such a row reads a call of the
port.

**NVSHMEM version of record** (decision of 2026-11-12). The version of record
is the one on the GPU node: 3.6.5, in the `triton-dist` environment. The
`triton` environment has 3.3.20, only as a dependency of PyTorch; it is not
the version of record. Both numbers are taken from the decision; this revision
did not check them again. The first reading used `latest` (3.8.0); S6.8 reads
the frozen 3.6.5 archive and compares it with `latest` (sections 3 and 4.2).
Rule: a proof may rely only on guarantees that
already hold in 3.6.5. An item that the release notes date after 3.6.5 is
flagged in its row as "not relied on"; an item absent from the frozen archive
is likewise not relied on. Decision D7 lists the excluded items.

**Patterns.**

| Pattern | Meaning |
| --- | --- |
| a | A memory access, an atomic or a fence, with a scope and an ordering semantics |
| b | An event on a monotone counter, or a wait on one |
| c | An asynchronous transfer: an initiation event plus a completion event bound to a counter |
| none | No memory event: a query, an address computation or a pure value |

**Treatments.**

| Treatment | Meaning |
| --- | --- |
| `documented` | The cited documentation states the guarantee that is used |
| `weakest (Wn)` | The documentation states no guarantee, or omits the aspect named in the row; rule Wn of section 6 applies |
| `named assumption (An)` | The guarantee comes from assumption An of section 7 |
| `out of scope` | The name has no definition for the CUDA back end at the pin. It is not modelled; a kernel that calls it is rejected |

`out of scope` is a fourth label, outside the three treatments of the ticket.
The user accepted it on 2026-11-12. It follows the map, which excludes AMD
back ends.

**Rows with scope and semantic strings.** Such a row has one treatment. It is
`documented` if the documentation of its front end defines strings for it
(decision D5) and states everything else that the row uses. Its note then
names the strings that fall under A1 or get nothing. It is
`named assumption (A1)` if it cannot be used without A1: its return value is
not documented, or the documentation of its front end defines none of its
strings. Its note names the clause of A1.

**Evidence, inference, decision.** Section 4 holds evidence: what a source
says, quoted. In the tables the columns `Evidence` and `Source` are evidence,
`Note` is inference and `Treatment` is the decision. Sections 6 and 7 hold the
decisions that apply to many rows. Section 9 lists the user's decisions of
2026-11-12, of 2026-11-13 and of 2026-11-21, and section 10 lists what no
decision covers yet.

## 2. Enumeration

The names were read from the pinned source with Python `ast`; no source file
was imported or executed. Each table was then compared with the enumerated
names by a script: every name has exactly one row and no row is extra.

| Module | Rule | Names |
| --- | --- | --- |
| `dl.*` | `__all__` of `python/triton_dist/language/__init__.py` | 25 |
| `dl.tma.*` | `__all__` of `python/triton_dist/language/tma/__init__.py`, without its 6 encoding constants | 5 |
| `libshmem_device.*` | top-level functions of `extra/libshmem_device.py` (85), plus `sync`, which only the CUDA back end defines | 86 |
| `language_extra` | top-level functions of `extra/language_extra.py` (13) united with those of `extra/cuda/language_extra.py` (50); 10 names are in both. A helper whose name starts with one underscore is private and not listed | 53 |
| TileScale, kernel side | top-level functions of `tilelang/language/distributed/{common,comm,sync,multimem}.py` (27), plus the functions of `copy_op.py`, `atomic.py` and `builtin.py` that take `src_pe` or `dst_pe` (4), and `fence_gpu`/`fence_sys` from `builtin.py` (2; S6.8) | 33 |
| TileScale, host side | the signal utilities of `tilelang/distributed/host.py` | 2 |
| Further names of the tutorials in scope | the three names that the decision of 2026-11-12 adds: `set_signal` and `wait_eq` of `triton_dist.kernels.common_ops`, and base Triton `tl.atomic_add` with `sem` and `scope` | 3 |
| K-M imported common helpers | the three used names in pinned `python/triton_dist/kernels/nvidia/common_ops.py`, section 5.8 | 3 |
| NVSHMEM host, on stream | `nvshmem.core.barrier` on a stream, called at T06:398 through `triton_dist.utils.nvshmem_barrier_all_on_stream`; added by the decision of 2026-12-03, section 5.9 | 1 |
| Total | | 211 |

The three names of section 5.7 were not enumerated. They come from the
decision and were located in tutorials 06, 07 and 08 by search.

Of the 85 generic `libshmem_device` functions, 60 have a definition in
`extra/cuda/libnvshmem_device.py` and 25 do not.

Not listed, because they are constants or types and not operations: the
comparison, signal, atomic-operation and team constants of
`libshmem_device.py`; the 6 constants of `dl.tma`; the TileScale enums
`BinaryRelation`, `WaitScope`, `WaitSemantics` and `MultimemReduceOp`.

Not covered, because they lie outside the modules the ticket names:
`extra/cuda/tma_language.py` (40 functions), the host-side functions of
`triton_dist.utils`, the other helpers under `triton_dist/kernels/`, base
Triton other than `tl.atomic_add`, and base TileLang (`T.tma_store_wait`,
`T.sync_threads`). The user decided on 2026-11-12 that they stay out until a
kernel in scope uses them. The DeepEP version 1 port calls `T.sync_threads` in
both of its forms, and `T.sync_warp`. Neither name has a row: D8 of section
6 and A4 and A5 of section 7 state how they are read. The host code of tutorials 01 to 08 does call
host-side utilities, for example `nvshmem_barrier_all_on_stream` and
`cudaMemcpyAsync`. These calls are host code, not kernel code, and have no
row, with one exception: section 5.9 has a row for the on-stream world
barrier, which tutorial 06 needs (#721, decision of 2026-12-03).

Section 5.10 (signed by the owner on 2026-12-12, #1362) adds rows for the base TileLang
synchronization calls that census root 9 uses and #89 admits
(`mbarrier_arrive`, `mbarrier_expect_tx`, `mbarrier_wait_parity`, `tma_copy`
with `barrier=`, `sync_threads`, `ws`). They were not enumerated, are not in
the total above, and section 8 counts them separately. The
named barriers that #89 also admits, `named_barrier_arrive` and
`sync_threads` with both operands, have no row and no reading. This follows the
user's decision of 2026-11-12 above and owner decision 1 (a) of 2026-12-10: no
base TileLang kernel in scope calls them, and no bench kernel calls
`named_barrier_arrive`. Their reading is deferred to #1557.

## 3. Sources

Paths with prefix `TD:` are in Triton-distributed at `7908e4e`; paths with
prefix `TS:` are in TileScale at `71e7145`; paths with prefix `TR:` are in
Triton at `v3.5.1`. Original URLs were accessed on 2026-11-11; the NVSHMEM
archive/latest comparison, CU-MM atomicity condition and pinned S6.8 additions
were read on 2026-11-13. Paths with prefix `TS9:` are in TileScale at
`9ba8a605`; they, TS-INSTR, E-NV28 and E-CU6 were read on 2026-11-17. CU-PG,
E-TS18 and E-TS19 were read on 2026-11-21, from the page as served that day
and from new clones at the two TileScale commits. TR-SEM, E-TR2 and E-TR3 were
read on 2026-11-30 from the raw file at the `v3.5.1` commit; the `core.py`
lines of E-TR3 and the TD-LEC lines of E-TD19 were read on 2026-12-01, the
latter from a clone at `7908e4e`. Paths with prefix `TL:` are in TileLang at `35850c06`
(full hash `35850c06875bcc84751417982bf7b4d662bafdbc`); they were read on
2026-12-09 from a clone at that commit, for section 5.10 (#1362). E-NV30 and
E-NV31 were read on 2026-12-13 from the 3.6.5 pages NV-ORD (as served on
2026-12-10) and NV-COLL (as served on 2026-12-05), both reporting
`docsearch:version` 3.6.5 (A13 reading 3, #1476).

| ID | Source |
| --- | --- |
| TD-PRIM | `TD:docs/primitives.md` |
| TD-API | `TD:docs/python-api/triton-dist.language.rst` |
| TD-SEM | `TD:docs/python-api/triton-dist.semantics.rst` |
| TD-T01 | `TD:tutorials/01-distributed-notify-wait.py` |
| TD-T07 | `TD:tutorials/07-overlapping-allgather-gemm.py` |
| TD-T08 | `TD:tutorials/08-overlapping-gemm-reduce-scatter.py` |
| TD-INIT | `TD:python/triton_dist/language/__init__.py` (names only) |
| TD-SMEM | `TD:python/triton_dist/language/smem_ops.py` (docstrings) |
| TD-TMA | `TD:python/triton_dist/language/tma/pipeline.py`, `TD:python/triton_dist/language/tma/tensormap.py` (docstrings) |
| TD-SH | `TD:python/triton_dist/language/extra/libshmem_device.py` (names; seven docstrings) |
| TD-SHC | `TD:python/triton_dist/language/extra/cuda/libnvshmem_device.py` (names and bound routine names only) |
| TD-LEC | `TD:python/triton_dist/language/extra/cuda/language_extra.py` (names; two docstrings; and, admitted by the user's decision af of 2026-12-01 (Q2), the element assertion and return type of `atomic_add` at lines 768–772 and 797, E-TD19) |
| TD-KCO | `TD:python/triton_dist/kernels/common_ops.py`, `TD:python/triton_dist/kernels/nvidia/common_ops.py` (names, bound routines and the atomic-support docstring at lines 155–157) |
| TR-CORE | `TR:python/triton/language/core.py` (atomic docstrings, including `atomic_add`; and, admitted by the user's decision af of 2026-12-01 (Q1), the body of `atomic_add` at lines 2347–2352, E-TR3) |
| TR-SEM | `TR:python/triton/language/semantic.py` (implementation, not documentation: `to_tensor` at lines 117–132, `atom_red_typechecking_impl` at lines 1311–1337, `atomic_add` at lines 1422–1429). Admitted for atomic add operands only: lines 1311–1337 and 1422–1429 by the user's decision of 2026-11-30 (#766), see E-TR2; lines 117–132 by the user's decision af of 2026-12-01 (Q1), see E-TR3 |
| TR-API | `TR:docs/python-api/triton.language.rst`, which lists `atomic_add`; its page is generated from the docstring. Rendered for `main`: <https://triton-lang.org/main/python-api/generated/triton.language.atomic_add.html> |
| TS-API | `TS:docs/distributed_api_reference.md` |
| TS-COMM | `TS:tilelang/language/distributed/comm.py` (docstrings) |
| TS-SYNC | `TS:tilelang/language/distributed/sync.py` (docstrings) |
| TS-MM | `TS:tilelang/language/distributed/multimem.py` (docstrings) |
| TS-COPY | `TS:tilelang/language/copy_op.py` (docstrings) |
| TS-BUILTIN | `TS:tilelang/language/builtin.py`, docstrings at lines 976–977, 1015–1016 and 1194–1201 |
| TS-ATOM | `TS:tilelang/language/atomic.py` (docstrings) |
| TS-INSTR | `TS:docs/programming_guides/instructions.md`, lines 191–192 |
| TS9-BUILTIN | `TS9:tilelang/language/builtin.py` (docstring of `sync_threads` at lines 702–703; parameters of `ld` at lines 1015–1023; `barrier_blocks` and `sync_blocks` at lines 981–997; `sync_warp` at lines 1082–1083) |
| TS9-COMMON | `TS9:tilelang/language/distributed/common.py` (parameters and docstrings of the waits at lines 130–157) |
| TS9-DEEPEP | `TS9:examples/distributed/deepseek_deepep/deepep.md`, line 190 |
| TL-BUILTIN | `TL:tilelang/language/builtin.py`, docstrings at lines 457–527 and 963–998 |
| TL-COPY | `TL:tilelang/language/copy_op.py`, docstring of `tma_copy` at lines 232–283 |
| TL-ALLOC | `TL:tilelang/language/allocate.py`, docstring of `alloc_barrier` at lines 193–208 |
| TL-WS | `TL:tilelang/cuda/language/warpgroup.py`, docstring of `WarpSpecialize` at lines 19–38 and the alias `ws` at line 60 |
| TL-INSTR | `TL:docs/programming_guides/instructions.md`, lines 225 and 268–271 |
| NV-MM | NVSHMEM 3.6.5, Memory Model: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/mem-model.html> |
| NV-ORD | NVSHMEM 3.6.5, Memory Ordering: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html> |
| NV-RMA | NVSHMEM 3.6.5, Remote Memory Access: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/rma.html> |
| NV-SIG | NVSHMEM 3.6.5, Signaling Operations: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/signal.html> |
| NV-SYNC | NVSHMEM 3.6.5, Point-To-Point Synchronization: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/sync.html> |
| NV-COLL | NVSHMEM 3.6.5, Collective Communication: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/collectives.html> |
| NV-SETUP | NVSHMEM 3.6.5, Library Setup, Exit, and Query: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/setup.html> |
| NV-TEAM | NVSHMEM 3.6.5, Team Management: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/teams.html> |
| NV-OVER | NVSHMEM 3.6.5, API overview: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/api/overview.html> |
| NV-FAQ | NVSHMEM 3.6.5, FAQ: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/faq.html> |
| NV-USE | NVSHMEM 3.6.5, Using NVSHMEM: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/using.html> |
| NV-LATEST | Comparison only: the same paths under <https://docs.nvidia.com/nvshmem/api/latest/> (3.8.0); E-NV22–E-NV24 are historical observations, not 3.6.5 guarantees |
| NV-REL | NVSHMEM release notes 3.6.5, 3.7.0, 3.7.1, 3.7.2 and 3.8.0: <https://github.com/NVIDIA/nvshmem/releases>. Used to date items, not as a source of guarantees |
| CU-MM | libcu++, Memory model: <https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/memory_model.html> |
| CU-AT | libcu++, `cuda::atomic`: <https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/synchronization_primitives/atomic.html> |
| CU-FE | libcu++, `cuda::atomic_thread_fence`: <https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/synchronization_primitives/atomic/atomic_thread_fence.html> |
| CU-PG | CUDA Programming Guide v13.5, section 5.4.4 "Synchronization Primitives" and sections 5.4.6.5–5.4.6.6 "Warp Shuffle Functions" / "Warp `__sync` Intrinsic Constraints" (<https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html>), plus sections 1.2.2.2, 2.3.2 and 3.2.2.2 (accessed 2026-11-21 for §5.4.4; 2026-12-05 for §5.4.6.5–5.4.6.6 and §1.2.2.2/§2.3.2/§3.2.2.2). Admitted as a source on 2026-11-21 (extended for A16 by list ct on 2026-12-05), within the limit of section 1 |

The frozen 3.6.5 manual is linked by the [official version index](https://docs.nvidia.com/nvshmem/api/versions1.json).
All eleven archive pages in the table returned HTTP 200 and report
`docsearch:version=3.6.5`; the same eleven `latest` paths report 3.8.0.
The earlier claim that only `latest` was available was incorrect. Section 4.2's
comparison checks every E-NV item against 3.6.5; no absence of a release-note
entry is used as proof of unchanged documentation.

The first draft of this document said that the text had changed since the
research ticket #11 read it on 2026-10-20. This revision could not confirm
that. Ticket #11 also read version 3.8.0, and its dossier already cites the
flush section, the counted signals and the `__syncthreads` note on
`nvshmem_fence`. What a proof may use is decided against 3.6.5, not against
that reading (decision D7).

The libcu++ pages are served under `unstable`; the unversioned path returned
404.

## 4. Evidence

### 4.1 Triton-distributed

- **E-TD1** (TD-SEM, "Memory Scope and Ordering"). `"gpu"`: "Synchronization
  visible only within the same GPU". `"sys"`: "Synchronization visible across
  the entire system (multiple GPUs/nodes)". `"acquire"`: "Ensures all previous
  writes by other threads are visible after the wait". `"release"`: "Ensures
  all previous writes by this thread are visible to other threads". No other
  scope or semantic value is defined.
- **E-TD2** (TD-SEM, "Signal-Based Synchronization"). `wait`: "Wait until n
  signals at ptr reach expected values". `notify`: "Send a signal to a specific
  rank". `consume_token`: "Establish data dependency between wait and memory
  access".
- **E-TD3** (TD-API). `wait(barrierPtrs, numBarriers, scope, semantic,
  waitValue=1)`: "Wait for distributed barriers"; scope is `"gpu"` or `"sys"`;
  semantic is `"acquire"`, `"release"`, "etc."; it returns a "Token for
  consume_token". `notify(ptr, rank, signal=1, sig_op="set",
  comm_scope="inter_node")`: "Send a signal to a remote rank"; `sig_op` is
  `"set"` or `"add"`; `comm_scope` is `"intra_node"` or `"inter_node"`.
- **E-TD4** (TD-SEM, "Token-Based Data Dependency"). With `consume_token` the
  load is "Guaranteed to execute after wait".
- **E-TD5** (TD-SEM, "Symmetric Memory Model"). `symm_at(ptr, rank)`: "Maps a
  local pointer to the corresponding address on another rank"; it "Enables
  direct load/store across ranks without explicit send/receive".
- **E-TD6** (TD-API). `rank`: "Get the current rank ID". `num_ranks`: "Get the
  total number of ranks".
- **E-TD7** (TD-PRIM; TD-API, "libshmem_device Module"). "Triton-distributed
  also expose all the NVSHMEM primitives to Python". "NVSHMEM/ROCSHMEM device
  API bindings. The API automatically dispatches to the appropriate backend."
  Each listed function has a one-line description and no ordering statement.
- **E-TD8** (TD-API, "language_extra Module"). `ld`: "Load with memory
  ordering". `st`: "Store with memory ordering". `atomic_add`: "Atomic add
  operation". `atomic_cas`: "Atomic compare-and-swap". `ld_vector`: "Load a
  vector". `st_vector`: "Store a vector". Each takes `scope` ("Memory scope")
  and `semantic` ("Memory semantic"). `__syncthreads`: "Block-level
  synchronization barrier". `tid`: "Get the thread index within a CTA".
  `pack`, `unpack`, `threads_per_warp`, `num_threads` and `num_warps` have
  one-line descriptions. No return value is described for `atomic_add` or
  `atomic_cas`.
- **E-TD9** (TD-API, "SIMT Operations", "Core Operations"). One-line
  descriptions of `simt_exec_region`, `vector`, `make_vector`, `zeros_vector`,
  `extract`, `insert`. `extern_call`: "Call an external library function".
- **E-TD10** (TD-SEM, "Producer-Consumer Model", "Best Practices"). The example
  stores a tile into a peer rank's buffer, calls `dl.notify` for that rank, and
  the consumer calls `dl.wait(..., "gpu", "acquire")` and then loads, with the
  comment "Now safe to compute on the tile". Best practice 5: "Use `"gpu"`
  scope for intra-node, `"sys"` for inter-node". Both contradict E-TD1, where
  `"gpu"` reaches "only within the same GPU".
- **E-TD11** (TD-T01, comments). Before the `notify`: "need a syncthreads to
  make sure all the data has been sent". "`notify` is also single thread
  scope".
- **E-TD12** (TD-SMEM, docstrings). `allocate_smem`: "Allocate shared memory
  with a swizzled layout". `smem_load`: "Load a scalar element from shared
  memory at given indices". `smem_store`: "Store a scalar value to shared
  memory at given indices". The others describe an index, a pointer or the end
  of the allocation.
- **E-TD13** (TD-TMA, docstrings). `TmaPipeline`: an "object owning barriers
  and buffers" with `producer_*` and `consumer_*` methods. `store_and_wait`:
  "TMA 2D store + commit_group + wait_group". `create_tmap_2d`: "Create and
  publish a 2D tensormap". No visibility or ordering statement.
- **E-TD14** (TD-LEC, docstring of the CUDA `atomic_add`). `scope`: "one of
  "gpu", "sys". default to "gpu"". `semantic`: "one of "release", "acquire",
  "relaxed", "acq_rel". default to "relaxed"". "returns: the result of
  atomic_add". It does not say whether the result is the value before or after
  the addition, and it defines no string. TD-LEC has one other docstring, on
  `multimem_ld_reduce_v4`; it names an instruction and states no guarantee.
  The generic `language_extra.py` has no docstring.
- **E-TD15** (TD-SH, docstrings). `set_rocshmem_ctx`: "ROCSHMEM only".
  `barrier_all_vec`: "ACLSHMEM only". `barrier_vec`: "ACLSHMEM Only". `my_pe`,
  `n_pes`, `int_p` and `remote_ptr`: "Both NVSHMEM and ROCSHMEM". They name
  back ends and state no guarantee. TD-SHC has no docstring.
- **E-TD16** (TD-LEC, signatures). The CUDA definitions of `ld`, `st` and
  `atomic_add` have the defaults `gpu` for the scope and `relaxed` for the
  semantic. Those of `ld_vector` and `st_vector` have the empty string for
  both. `atomic_cas` has no default.
- **E-TD17** (TD-KCO; TD-T07). For the CUDA back end
  `triton_dist.kernels.common_ops` binds `set_signal` to `_set_signal_cuda`
  and `wait_eq` to `_wait_eq_cuda` of `kernels/nvidia/common_ops.py`. Both are
  host functions that enqueue a CUDA driver routine on a stream:
  `cuStreamWriteValue32` or `cuStreamWriteValue64`, and `cuStreamWaitValue32`
  or `cuStreamWaitValue64` with the flag for equality. Neither has a
  docstring, and no page under `TD:docs` describes them; they occur only in
  the tutorial listings. Tutorial 07 comments the calls: "Notify the peer that
  the transmission is done" and "Waiting for the internode data ready". The
  kernel of tutorial 07 waits with `dl.wait(..., "gpu", "acquire")` on the
  words that `set_signal` and `putmem_signal_block` write. Tutorial 06 imports
  `wait_eq` too. The definitions take a tensor: `(signal_tensor, signal,
  stream)` and `(signal_tensor, signal, stream, require_i64)`. Tutorials 06
  and 07 pass an address (`.data_ptr()`), and tutorial 07 passes a fourth
  positional argument to `set_signal`. Nothing was executed; whether these
  tutorials run at the pin was not tested.
- **E-TD18** (TD-T08). `val = tl.atomic_add(counter_ptr + counter_id, 1,
  sem="release", scope="gpu")`, then `dl.notify(barrier_ptr + counter_id,
  rank, signal=1, comm_scope="gpu")` if `val` equals the number of tiles of
  the rank minus one. Comment: "it means the current tile is the last one to
  be completed for this rank".
- **E-TD19** (TD-LEC, implementation; admitted by the user (decision af, Q2),
  2026-12-01, for these two facts only). `atomic_add` asserts
  `ptr.dtype.is_ptr() and ptr.dtype.element_ty.is_int()`, "ptr must be a
  pointer of int" ([lines 768–772](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/extra/cuda/language_extra.py#L768-L772)), and its result has
  `dtype=ptr.dtype.element_ty` ([line 797](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/extra/cuda/language_extra.py#L797)). The rest of lines
  754–799, including the instruction it emits, is not admitted.

### 4.2 NVSHMEM

The quotations below are from 3.6.5 unless marked `latest only`. The
comparison table identifies the archive page for every item and quotes changed
wording beside the version-of-record evidence.

- **E-NV1** (NV-ORD, `nvshmem_fence`). "All operations on symmetric data
  objects issued to a particular PE prior to the call to `nvshmem_fence` are
  guaranteed to be delivered before any subsequent operations on symmetric data
  objects to the same PE. `nvshmem_fence` guarantees order of delivery, not
  completion." It "can enforce memory store ordering only for the calling
  thread" and "does not have an effect on the ordering between memory accesses
  issued by the target PE". The Notes also say: "nvshmem_quiet guarantees completion of all operations on symmetric data objects which makes the updates visible to all other PEs." This unconditional wording is part of the D2 conflict (section 10 item 4).
- **E-NV2** (NV-ORD, `nvshmem_quiet`, 3.6.5). It "ensures completion of all operations on symmetric data objects issued by the calling PE". "On systems with only NVLink, all operations on symmetric data objects are guaranteed to be complete and visible to all PEs when nvshmem_quiet returns. On systems with both NVLink and InfiniBand, visibility is only guaranteed at the destination PE." "A call to nvshmem_quiet by a thread completes the operations posted prior to calling nvshmem_quiet." The local/non-collective and non-notification wording is absent from 3.6.5; the comparison below quotes the newer wording.
- **E-NV3** (NV-ORD, table; NV-MM, "Ordering of Operations"). The table marks
  memory store, blocking put and blocking AMO under both Fence and Quiet,
  non-blocking put under both, and blocking get under neither. NV-MM says:
  "Non-blocking operations are not ordered by calls to `nvshmem_fence`." The
  two disagree on non-blocking put.
- **E-NV4** (NV-RMA, `nvshmem_put`). "The routines return after the data has
  been copied out of the source array on the local PE. The delivery of data
  words into the data object on the destination PE may occur in any order.
  Furthermore, two successive put routines may deliver data out of order unless
  a call to `nvshmem_fence` is introduced between the two calls."
- **E-NV5** (NV-RMA, `nvshmem_put_nbi`). "The routines return after initiating
  the operation. The operation is considered complete after a subsequent call
  to `nvshmem_quiet`."
- **E-NV6** (NV-RMA, `nvshmem_get`, `nvshmem_get_nbi`). Blocking: "The routines
  return after the data has been delivered to the dest array on the local PE."
  Non-blocking: "At the completion of `nvshmem_quiet`, the data has been
  delivered to the dest array on the local PE."
- **E-NV7** (NV-RMA, `nvshmem_p`). "these routines start the remote transfer
  and may return before the data is delivered to the remote PE. Use
  `nvshmem_quiet` to force completion".
- **E-NV8** (NV-SIG, `nvshmem_put_signal`). "The completion of signal update
  ... on the remote PE indicates the delivery of its corresponding dest data
  words". "Without a memory-ordering operation, there is no implied ordering
  between the signal update of a put-with-signal routine and another data
  transfer."
- **E-NV9** (NV-SIG, `nvshmem_put_signal_nbi`). "The routines return after
  initiating the operation. The operation is considered complete after a
  subsequent call to `nvshmem_quiet`." Two successive ones "may deliver data
  out of order unless a call to `nvshmem_fence` is introduced".
  Between those sentences the description says "The delivery of signal flag on
  the remote PE indicates only the delivery of its corresponding dest data
  words into the data object on the remote PE."
- **E-NV10** (NV-SIG, `nvshmemx_signal_op`). It "atomically updates sig_addr
  with signal using operation sig_op on the specified PE".
- **E-NV11** (NV-SYNC, `nvshmem_signal_wait_until`). It "blocks until the value
  contained in the signal data object, sig_addr, at the calling PE satisfies
  the wait condition". The object "is expected only to be updated as a signal,
  through the signaling operations available in Section NVSHMEM_PUT_SIGNAL and
  Section NVSHMEM_PUT_SIGNAL_NBI". "Implementations must ensure that
  `nvshmem_signal_wait_until` does not return before the update of the memory
  indicated by sig_addr is fully complete."
- **E-NV12** (NV-SIG and NV-MM, "Atomicity Guarantees"). Signal operations
  "complete as if performed atomically with respect to" other signal
  operations, signal-fetch and "any point-to-point synchronization routine that
  accesses the signal data object using the same datatype". Undefined
  behaviour: "When NVSHMEM atomic operations and non-NVSHMEM operations (e.g.,
  load and store operations) are used to access the same location
  concurrently."
- **E-NV13** (NV-COLL, `nvshmem_barrier_all`, `nvshmem_barrier`). It "blocks
  the calling PE until all PEs have called `nvshmem_barrier_all`". Before that
  it "ensures completion of all previously issued memory stores and remote
  memory updates". The team form does the same over a team. The team-barrier description further states: "nvshmem_barrier ensures that all previously issued stores and remote memory updates, including AMOs and RMA operations, done by any of the PEs in the active set are complete before returning. On systems with only NVLink, updates are globally visible, whereas on systems with both NVLink and InfiniBand, NVSHMEM only guarantees that updates to the memory of a given PE are visible to that PE."
  **How the model expresses E-NV13** (owner's decision of 2026-12-06, item (d)). Two
  lowerings carry it, with different scopes:
  - *Device PE barrier, M6* (#1091; `libshmem_device.barrier_all_block`, the only PE
    barrier a front end lowers). Only the calling agent's own transfers count (D7), and
    the guarantee sits at the arrival, as in the `barrier_all` wording ("Before that"):
    `PendingArrival` (a case of `PendingFence`, `Exec.lean`) holds the caller's
    rendezvous arrival back while the caller has a bound transfer pending, and
    `BarrierCompletionEdge` (`HB.lean`) orders each such delivery before every member's
    return, with D2 checked at the returning member. Transfers of another block or warp,
    and unbound (W5) transfers, are not covered and remain `Fault`s when they outlive
    their space (`DeliveryPremises.md`). A caller whose own bound transfer can never be
    delivered stops silently at its arrival; only `CanCompleteFromEveryPrefix` reports it
    (`tests/lean/dist/M6SilentDeadlock.lean`).
  - *Host on-stream barrier, §5.9* (`host_barrier_on_stream`,
    `HostBarrier.lean`). The barrier's proxy CTA on each PE first waits, for each counted
    issuing agent `a` of every team PE's covered prefix, on `.delivered a` with `.ge c_a`,
    where `c_a` comes from the issuer's own PE (`Call.plan`), then runs the rendezvous.
    The existing counting and rendezvous edges give the order, with D2 at the destination.
    It covers every counted unsignalled transfer of every team PE, whatever agent issued
    it, and its counts are supplied per launch. Its rendezvous is a PE-barrier event, so
    `PendingArrival` applies to the proxy's arrival, but it never holds there, because the
    proxy issues no transfers.
  - *Ledger rows* (`TargetLedger.md`, by the barrier their sources call; no row cites a
    result that uses M6 yet). M6: D3 `all_to_all_v_2d_inter_node_kernel` and D6
    `_copy_and_reset_and_barrier_all_kernel`, which call `barrier_all_block`; the T08
    intra-node ring kernels of `reduce_scatter_mesh_fixed.py` call it too but have no row
    of their own. §5.9: K13 and K14 (T06:398), K20 (RS:608), K21 and the primary T08
    launch (RS:828), K3 (the fixed T03 initialization), D1 (the fixed host) and D5
    (`D5:673`), which call `nvshmem_barrier_all_on_stream`.
- **E-NV14** (NV-COLL, `nvshmem_sync`, `nvshmem_sync_all`). It blocks until all
  PEs of the team have called it and "only ensures completion and visibility of
  previously issued memory stores and does not ensure completion of remote
  memory updates issued via NVSHMEM routines".
- **E-NV15** (NV-MM, "Visibility Guarantees"). On systems with NVLink and
  InfiniBand the synchronization operations "only guarantee visibility of
  updates to the local PE's symmetric objects. However, on systems with only
  NVLink, these operations guarantee global visibility".
- **E-NV16** (NV-OVER, NVSHMEM API Extensions for GPU Threads). "These extension APIs are collective calls that must be called by every
  thread in the scope of the API and with exactly the same arguments."
  Otherwise "the call results in erroneous behavior or a deadlock".
- **E-NV17** (NV-SETUP, `nvshmem_ptr`). It "returns an address that may be used
  to directly reference dest on the specified PE ... ordinary loads and stores
  to dest may be performed". It returns a null pointer when the object cannot
  be reached by loads and stores.
- **E-NV18** (NV-SETUP, `nvshmemx_mc_ptr`). It "returns a multicast address
  corresponding to the specified symmetric address and the team", for use with
  multimem operations "exclusively". The hardware condition names "third-generation NVSwitch systems (NVLink4) with Hopper and later GPU architectures". "On unsupported platforms, this API returns a nullptr." Passing this multicast address to an NVSHMEM argument requiring a symmetric address "results in undefined behavior." These excerpts document the pointer requirement, not helper atomicity or reduction order; the access/conflict text is E-NV27.
- **E-NV19** (NV-SETUP, NV-TEAM). `nvshmem_my_pe` returns "an integer between
  0 and npes - 1"; `nvshmem_n_pes` "the number of PEs running in the program".
  `nvshmem_team_my_pe`, `nvshmem_team_n_pes` and `nvshmem_team_translate_pe`
  return the team-relative values, or -1 for an invalid team.
- **E-NV20** (NV-COLL, introduction, `nvshmem_broadcast`, `nvshmem_fcollect`).
  "Upon return from a broadcast routine ... the dest data object is updated.
  The source data object may be safely reused." The same holds for fcollect.
  "Concurrent accesses to symmetric memory by an NVSHMEM collective routine and
  any other means of access—where at least one updates the symmetric
  memory—results in undefined behavior."
- **E-NV21** (NV-FAQ). "For synchronization with flag, the application must use nvshmem_wait_until or nvshmem_test API. A plain while loop or if condition to check flag value is not sufficient. NVSHMEM needs to perform consistency operation to ensure that the data is visible to the GPU after synchronization using flag value."
- **E-NV22** (`latest only`, NV-LATEST ordering page, notes of `nvshmem_fence` and `nvshmem_quiet` on GPU
  threads). "In device code, making an operation visible to the thread that
  calls `nvshmem_fence` means ensuring that the operation has been issued
  before the fence is called". "after a block-scoped Put operation returns and
  all threads in the CTA synchronize with `__syncthreads`, a single thread in
  the CTA may call `nvshmem_fence` before issuing a signal". For `quiet`: "The
  same rule applies to GPU threads. If multiple threads issue NVSHMEM
  operations and then synchronize so that those operations have been issued
  before a single elected thread calls `nvshmem_quiet`, the single
  `nvshmem_quiet` call completes the preceding operations." Absent from the corresponding 3.6.5 archive page; not relied on (D7).
- **E-NV23** (`latest only`, NV-LATEST ordering page, `nvshmemx_flush`, `_warp`, `_block`, `_on_stream`). The
  routines "ensure local completion of outstanding nonblocking Put operations
  issued by the calling PE". "Flush does not guarantee that data is visible at
  the destination PE and does not replace `nvshmem_quiet` or `nvshmem_fence`." Absent from the corresponding 3.6.5 archive page; not relied on (D7).
- **E-NV24** (`latest only`, NV-LATEST signal page, counted signals). "The NVSHMEM counted signaling
  extensions copy a payload and increment a remote counter by the number of
  bytes delivered. They also provide operations to reset, load, and wait on
  the counted signal data object." The routines are
  `nvshmemx_signal_counted_reset`, `_load`, `_wait_until` and
  `nvshmemx_putmem_signal_counted_nbi_block`. Absent from the corresponding 3.6.5 archive page; not relied on (D7).
- **E-NV25** (NV-REL). 3.6.5 was published on 2026-03-24. 3.7.0 (2026-06-11):
  "Added `nvshmemx_flush` APIs to provide source-buffer reusability without
  guaranteeing remote visibility." 3.8.0 (2026-09-22): "Added counted-signal
  APIs (based on counted writes) for block-scoped CFT transfers." 3.8.0, bug
  fixes: "Fixed memory visibility after device-side signal waits." The release
  notes list features and fixes. They do not record changes of the
  documentation text.
- **E-NV26** (NV-REL, "Limitations", the same sentence in the notes of 3.6.5
  and of 3.8.0). "`nvshmem_barrier*`, `nvshmem_quiet`, and `nvshmem_wait_until`
  only ensure ordering and visibility between the source and destination PEs.
  They *do not* ensure global ordering and visibility."
- **E-NV27** (NV-USE, Data Consistency). The access list includes "Direct multimem load reduce and store broadcast operations (for example, using a pointer that was returned by nvshmemx_mc_ptr)". "Two operations that were issued by the same PE or different PEs, and that access the same memory location in parallel, are in conflict when one or more of the operations performs a write. These conflicts result in undefined behavior in the OpenSHMEM memory model. An exception is made when the operations are a combination of AMOs or AMOs and wait/test operations. A second exception is made when the operations are a combination of signal updates and wait/test operations." "Updates to globally accessible objects are unordered. A PE can enforce the ordering of its updates with respect to accesses performed by the target PE using the nvshmem_fence operation. When updates performed by a PE must be ordered or made visible to PEs other than the target PE, use the nvshmem_quiet operation." No direct reduce-store, reduction order or atomic multicast operation is specified by this access list. See [MultimemSources](MultimemSources.md).
- **E-NV28** (NV-ORD, notes of `nvshmem_fence`; read on 2026-11-17). "The
  nvshmem_fence routine can enforce memory store ordering only for the calling
  thread. Thus, to ensure ordering for memory stores performed by a thread
  that is not the thread calling nvshmem_fence, the update must be made
  visible to the calling thread according to the rules of the memory model
  associated with the threading environment." E-NV1 has the first sentence.
  The notes of `nvshmem_quiet` have the same two sentences with
  `nvshmem_quiet` in place of `nvshmem_fence`. The 3.6.5 page has no note on
  GPU threads (E-NV22 is absent from it).
- **E-NV29** (NV-USE, "Example NVSHMEM Program"; read on 2026-12-03). The
  example kernel `simple_shift` performs a device-side put,
  `nvshmem_int_p(destination, mype, peer)`. The host launches it with
  `simple_shift<<<1, 1, 0, stream>>>(destination);`, then calls
  `nvshmemx_barrier_all_on_stream(stream);`, then
  `cudaMemcpyAsync(&msg, destination, sizeof(int), cudaMemcpyDeviceToHost, stream);`,
  all on the same stream. The text says: "The kernel is launched asynchronously
  on stream, followed by an NVSHMEM barrier on the stream to ensure that all
  updates have completed, and an asynchronous copy to copy the updated
  destination value to the host." Each PE reads only its own `destination`,
  which the previous PE in the ring wrote.
- **E-NV30** (NV-ORD, notes of `nvshmem_quiet`). "In an NVSHMEM program with
  multithreaded PEs, it is the user’s responsibility to ensure ordering
  between operations issued by the threads in a PE that target symmetric
  memory and calls by threads in that PE to nvshmem_quiet ." The notes of
  `nvshmem_fence` have the same sentence with `nvshmem_fence`. The next two
  sentences are E-NV28's.
- **E-NV31** (NV-COLL, `nvshmem_barrier_all`, Description; the entry also
  declares `nvshmemx_barrier_all_block`). "In a multithreaded NVSHMEM program,
  only the calling thread is blocked, however, it may not be called
  concurrently by multiple threads in the same PE." E-NV13 has the sentences
  that follow it.
- **E-NV32** (NV-USE, "Data Consistency"; NV-SYNC, opening of the section; (a)
  read on 2026-12-14, (b) on 2026-12-13). (a) Among the cases in which "two
  memory accesses by the same PE are guaranteed to occur in order": "The first
  access is a wait or test call that is followed by a read operation and both
  operations target local symmetric memory." The passage names no routine;
  LitmusTable.md quotes it as L-NV5. (b) The Point-To-Point Synchronization
  section, which describes `nvshmem_signal_wait_until` (E-NV11), opens: "The
  point-to-point synchronization routines can be used to portably ensure that
  memory access operations observe remote updates in the order enforced by the
  initiator PE using the nvshmem_fence and nvshmem_quiet routines." No
  sentence names `nvshmem_signal_wait_until` as a wait call of (a); decision
  D9 reads it so.

No binding of TD-SHC names a flush routine or a counted-signal routine.

#### Comparison against the frozen 3.6.5 manual

“Same” refers to the passages used in the entry, not to entire pages. Every API
URL below returned 200 and version 3.6.5 on 2026-11-13. Release entries E-NV25/26
are explicitly release-note evidence, not version-tagged API pages.

| Evidence | 3.6.5 source | Comparison with the previous `latest` evidence |
| --- | --- | --- |
| E-NV1 | [gen/api/ordering.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html#nvshmem-fence) | Same in 3.6.5. |
| E-NV2 | [gen/api/ordering.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html#nvshmem-quiet) | Different: explicit NVLink-only global visibility; mixed-fabric destination visibility. No local/non-collective or non-notification wording. Thread note uses prior rather than before. 3.6.5 wording: "On systems with only NVLink, all operations on symmetric data objects are guaranteed to be complete and visible to all PEs when nvshmem_quiet returns. On systems with both NVLink and InfiniBand, visibility is only guaranteed at the destination PE."; "A call to nvshmem_quiet by a thread completes the operations posted prior to calling nvshmem_quiet." Latest wording: "is a local, non-collective operation"; "the call does not synchronize with or notify other PEs"; "Visibility is only guaranteed at the destination PE."; "posted before calling" (NV-LATEST). |
| E-NV3 | [ordering](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html), [memory model](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/mem-model.html#ordering-of-operations) | Same in 3.6.5. |
| E-NV4 | [gen/api/rma.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/rma.html#nvshmem-put) | Same in 3.6.5. |
| E-NV5 | [gen/api/rma.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/rma.html#nvshmem-put-nbi) | Same in 3.6.5. |
| E-NV6 | [gen/api/rma.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/rma.html) | Same in 3.6.5. |
| E-NV7 | [gen/api/rma.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/rma.html#nvshmem-p) | Same in 3.6.5. |
| E-NV8 | [gen/api/signal.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/signal.html#nvshmem-put-signal) | Same in 3.6.5. |
| E-NV9 | [gen/api/signal.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/signal.html#nvshmem-put-signal-nbi) | Same in 3.6.5 (page read again on 2026-12-14). |
| E-NV10 | [gen/api/signal.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/signal.html#nvshmemx-signal-op) | Same in 3.6.5. |
| E-NV11 | [gen/api/sync.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/sync.html#nvshmem-signal-wait-until) | Same in 3.6.5 (page read again on 2026-12-14). |
| E-NV12 | [memory model](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/mem-model.html#atomicity-guarantees), [signals](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/signal.html) | Same guarantee; `e.g.` rather than `for example` in NV-MM (signal atomicity passage unchanged). 3.6.5 wording: "When NVSHMEM atomic operations and non-NVSHMEM operations (e.g., load and store operations) are used to access the same location concurrently." Latest wording: "When NVSHMEM atomic operations and non-NVSHMEM operations (for example, load and store operations) are used to access the same location concurrently." (NV-LATEST). |
| E-NV13 | [gen/api/collectives.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/collectives.html) | Same guarantee; `active set` rather than `team` in the team-barrier sentence (both pages read again on 2026-11-17). 3.6.5 wording: "done by any of the PEs in the active set are complete before returning". Latest wording: "done by any of the PEs in the team are complete before returning" (NV-LATEST). |
| E-NV14 | [gen/api/collectives.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/collectives.html#nvshmem-sync) | Same guarantee; `via` rather than `through`. 3.6.5 wording: "only ensures completion and visibility of previously issued memory stores and does not ensure completion of remote memory updates issued via NVSHMEM routines". Latest wording: "only ensures completion and visibility of previously issued memory stores and does not ensure completion of remote memory updates issued through NVSHMEM routines" (NV-LATEST). |
| E-NV15 | [gen/mem-model.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/mem-model.html#visibility-guarantees) | Same in 3.6.5. |
| E-NV16 | [api/overview.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/api/overview.html) | Same guarantee; `These extension APIs` rather than repeating the two suffixes. 3.6.5 wording: "These extension APIs are collective calls that must be called by every thread in the scope of the API and with exactly the same arguments." Latest wording: "The `_block` and `_warp` extension APIs are collective calls that must be called by every thread in the scope of the API and with exactly the same arguments." (NV-LATEST). |
| E-NV17 | [gen/api/setup.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/setup.html#nvshmem-ptr) | Same in 3.6.5. |
| E-NV18 | [gen/api/setup.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/setup.html#nvshmemx-mc-ptr) | Same in 3.6.5. |
| E-NV19 | [teams](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/teams.html), [queries](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/setup.html) | Same in 3.6.5. |
| E-NV20 | [gen/api/collectives.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/collectives.html) | Same in 3.6.5. |
| E-NV21 | [faq.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/faq.html) | Same in 3.6.5. |
| E-NV22 | [gen/api/ordering.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html) | Absent from 3.6.5: both later GPU-thread notes. |
| E-NV23 | [gen/api/ordering.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html) | Absent from 3.6.5: flush APIs. |
| E-NV24 | [gen/api/signal.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/signal.html) | Absent from 3.6.5: counted signals. |
| E-NV25 | [3.6.5](https://github.com/NVIDIA/nvshmem/releases/tag/v3.6.5-0), [3.7.0](https://github.com/NVIDIA/nvshmem/releases/tag/v3.7.0-0), [3.8.0](https://github.com/NVIDIA/nvshmem/releases/tag/v3.8.0-0) release notes | Release history: later additions/fix belong to 3.7.0/3.8.0, not this manual. |
| E-NV26 | [3.6.5 release notes](https://github.com/NVIDIA/nvshmem/releases/tag/v3.6.5-0) | Same limitation in 3.6.5; manual conflict remains open. |
| E-NV27 | [using.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/using.html#data-consistency) | Same in 3.6.5; newly recorded access/conflict passage. |
| E-NV28 | [gen/api/ordering.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html#nvshmem-fence) | Same in 3.6.5 and `latest` (both read on 2026-11-17); in `latest` the GPU-thread note E-NV22 follows it. |
| E-NV29 | [using.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/using.html#example-nvshmem-program) | Same in 3.6.5 and 3.8.0 ([3.8.0 page](https://archive.docs.nvidia.com/nvshmem/api/3.8.0/using.html#example-nvshmem-program); both read on 2026-12-03): identical example code and identical barrier sentence. Only an unrelated sentence differs: 3.6.5 "A stream is created and a symmetric integer called destination is allocated on every PE."; 3.8.0 "The example creates a stream and allocates a symmetric integer called destination on every PE." |
| E-NV30 | [gen/api/ordering.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html#nvshmem-quiet) | 3.6.5 only (read 2026-12-13); `latest` not compared. |
| E-NV31 | [gen/api/collectives.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/collectives.html) | 3.6.5 only (read 2026-12-13); `latest` not compared. |
| E-NV32 | [using.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/using.html#data-consistency), [gen/api/sync.html](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/sync.html) | 3.6.5: (a) read 2026-12-14, (b) read 2026-12-13. (b) same in 3.6.5 (page read again on 2026-12-14). |

### 4.3 CUDA C++ memory model

- **E-CU1** (CU-MM, "Scope Relationships"). "Each thread in the system is
  related to each other thread in the system by the system thread scope".
  "Each GPU thread is related to each other GPU thread in the same CUDA device
  and within the same memory synchronization domain by the device thread
  scope". Block scope relates the threads of one thread block.
- **E-CU2** (CU-MM, "Data Races"). A program has a data race if it contains
  "two potentially concurrent conflicting actions, at least one of which is not
  atomic at a scope that includes the thread that performed the other
  operation, and neither happens before the other". "Any such data race results
  in undefined behavior."
- **E-CU3** (CU-MM, fences; CU-FE). A release synchronizes with an acquire only
  if "each operation ... specifies a scope that includes the thread that
  performed each other operation". `cuda::atomic_thread_fence(order, scope)`
  "Establishes memory synchronization ordering of non-atomic and relaxed atomic
  accesses, as instructed by order, for all threads within scope".
- **E-CU4** (CU-AT). `cuda::atomic<T, Scope>` "has the same interface and
  semantics as `cuda::std::atomic`", with a thread scope.

- **E-CU5** (CU-MM, [Atomicity](https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/memory_model.html#atomicity), accessed 2026-11-13).
  "An atomic operation is atomic at the scope it specifies if" one of the
  listed conditions holds. For system scope when "it affects an object in GPU memory"
  and only GPU threads access it, the native-atomic P2P attribute
  `cudaDevP2PAttrNativeAtomicSupported` queried "between each accessing srcDev and the GPU where the object resides, dstDev"
  "is 1", "or only GPU threads from a single GPU concurrently access it."
  This is a platform condition, not a
  consequence of spelling the scope `sys`. The pinned TD-KCO docstring of
  [`barrier_all_intra_node_atomic_cas_block`, lines 155–157](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L155-L157)
  independently requires atomic support and excludes unsupported PCIe memory.
  No hardware query was run. The user decided on 2026-11-13 to register the
  condition as a named assumption (A8, section 7). The clause in full, read
  again on 2026-11-17: "it affects an object in GPU memory, only GPU threads
  access it, and \*val returned from cudaDeviceGetP2PAttribute(&val,
  cudaDevP2PAttrNativeAtomicSupported, srcDev, dstDev) between each accessing
  srcDev and the GPU where the object resides, dstDev, is 1, or only GPU
  threads from a single GPU concurrently access it." On the page the last two
  alternatives are a nested list under "and".
- **E-CU6** (CU-MM, "Example: Message Passing", accessed 2026-11-17). "The
  following example passes a message stored to the x variable by a thread in
  block 0 to a thread in block 1 via the flag f". Thread 0 of block 0 executes
  `x = 42;` and `flag.store(1, memory_order_release);`. Thread 0 of block 1
  executes `while(flag.load(memory_order_acquire) != 1);` and
  `assert(x == 42);`. Both declare `cuda::atomic_ref<int,
  cuda::thread_scope_device> flag(f);`. The waiting side is a loop with an
  empty body whose condition is an atomic load. The page does not say that
  such a loop is one operation.
- **E-CU7** (CU-PG, 5.4.4.1 "Thread Block Synchronization Functions"; fetched
  on 2026-11-21 and compared with the page text). Of `void __syncthreads();`
  and its three variants: "`__syncthreads*()` wait until all non-exited
  threads in the thread block simultaneously reach the same
  `__syncthreads*()` intrinsic call in the program or exit." And:
  "`__syncthreads*()` provide memory ordering among participating threads:
  the call to `__syncthreads*()` intrinsics strongly happens before (see C++
  specification [intro.races]) any participating thread is unblocked from the
  wait or exits." Both sentences are about the CUDA C++ intrinsic. They do
  not say which front-end call is that intrinsic.
- **E-CU8** (CU-PG, 5.4.4.2 "Warp Synchronization Function"; fetched on
  2026-11-21). Of `void __syncwarp(unsigned mask = 0xFFFFFFFF);`: "Calling
  `__syncwarp(mask)` provides memory ordering among the participating threads
  within a warp named in mask: the call to `__syncwarp(mask)` strongly happens
  before (see C++ specification [intro.races]) any warp thread named in mask
  is unblocked from the wait or exits." No row and no entry uses this item:
  the decision of 2026-11-21 puts `T.sync_warp` under A5.
- **E-CU9** (CU-PG v13.5, §5.4.6.5 "Warp Shuffle Functions" and §5.4.6.6 "Warp
  `__sync` Intrinsic Constraints"; accessed 2026-12-05). Of `__shfl_sync` and
  `__shfl_up_sync`: "Warp shuffle functions exchange a value between non-exited
  threads within a warp without the use of shared memory." For `__shfl_up_sync`,
  "The source lane index will not wrap around the value of `width`, so the lower
  `delta` lanes will remain unchanged." On memory ordering (§5.4.6.5): "These
  intrinsics do not imply a memory barrier. They do not guarantee any memory
  ordering." Under §5.4.6.6, each bit in `mask` corresponds to a thread's lane
  ID (`threadIdx.x % warpSize`), and all non-exited threads specified in `mask`
  must execute the intrinsic at the same program point with the same mask value.
- **E-CU10** (CU-PG v13.5, §1.2.2.2, §2.3.2, and §3.2.2.2; accessed 2026-12-05;
  quoted as supporting evidence only for A16). §1.2.2.2: "threads are organized
  into groups of 32 threads called warps." §3.2.2.2: "each warp contains threads
  of consecutive, increasing thread IDs with the first warp containing thread 0"
  and "the warp size, which is equal to 32".

### 4.4 TileScale

- **E-TS1** (TS-API, introduction, "Peer Memory Operations"). TileScale adds
  "experimental single-node, multi-GPU CUDA primitives". "Multi-node execution,
  NVSHMEM, and a general-purpose distributed runtime are outside the current
  scope." The peer operations "use CUDA IPC or VMM mappings ... They do not
  call NVSHMEM."
- **E-TS2** (TS-API, "Rank Queries"). `T.get_rank()`: "Current local process
  rank". `T.get_num_ranks()`: "Size of the initialized local process group".
  `kernel.initialize` "must run before kernels that call rank queries, remap
  peer addresses, or create remote TMA descriptors".
- **E-TS3** (TS-API, "Peer Memory Operations"). "A PE value of -1, or an
  omitted src_pe/dst_pe, keeps the local address. A non-negative PE remaps the
  corresponding address by allocator-relative offset. A copy cannot make both
  sides remote in the same operation."
- **E-TS4** (TS-API, same section). Remote TMA covers PEs 0 through 7. Outside
  that range a remote TMA copy "issues no operation, which stalls a load
  waiting on its mbarrier".
- **E-TS5** (TS-API; TS-COMM docstrings). `T.ld(src, value, scope="gpu",
  sem="weak", na, nc, src_pe)`, `T.st(dst, value, scope="gpu", sem="weak", na,
  dst_pe)`. `T.atom_add` "is the distributed uint32 atomic-add intrinsic and
  supports gpu or sys scope with relaxed, acquire, release, or acq_rel
  semantics"; its docstring adds "return the previous value". The values
  `weak` and `volatile` are not defined. `nc=True` "must not be used on memory
  a peer may write during the kernel".
- **E-TS6** (TS-API, "Wait and Barrier Operations"; TS-SYNC docstrings).
  `T.wait_eq` ... `T.wait_lt(value, expected, peer=-1, scope="sys",
  semantics="acquire")`: "Wait until value == expected" and likewise for the
  other relations. "Valid wait scopes are sys and gpu; valid semantics are
  acquire and volatile. A non-negative peer remaps the polled address to that
  peer."
- **E-TS7** (TS-API, same section). The barrier helpers are listed by name.
  "Cross-GPU correctness still depends on using peer-visible storage and the
  appropriate system-scope ordering."
- **E-TS8** (TS-SYNC docstrings). `barrier_blocks`: "Rendezvous all blocks of
  every rank at a system-level barrier. Issues a system-scope release fence
  before arriving, so writes made before the call are ordered ahead of this
  rank's arrival ... the barrier does not currently emit an acquire fence on
  exit". `sync_blocks`: "a counter rendezvous only ... it provides no memory
  ordering in either direction".
- **E-TS9** (TS-API, "Multimem Operations"; TS-MM docstrings). One-line
  purposes: reduce-load a multicast region, broadcast a local region,
  reduce-store, store or add a signal "through a multicast address". For
  `multimem_tma_store`: "Shared-memory producer synchronization and async
  bulk-group completion are managed by the caller", followed by the sequence
  `T.fence_proxy_async()`, `T.sync_threads()`, the store, `T.tma_store_arrive()`
  and `T.tma_store_wait(0, False)`. No statement on atomicity, on visibility at
  other ranks or on the order of a reduction.
- **E-TS10** (TS-COPY docstring). `T.tma_copy` is a "TMA copy with
  user-managed synchronization": a load issues no wait and the user waits on
  the barrier; a store "omits the wait so the user can batch multiple stores
  before calling `T.tma_store_wait()`".
- **E-TS11** (TS-ATOM docstrings). `atomic_add`: "Atomically add `value` into
  `dst`"; `memory_order` is used only on the scalar path; `dst_pe` is the
  "Remote PE for symmetric destination addressing". No scope is stated.
- **E-TS12** (TS-API, "Host Utilities"). `set_signal` "Enqueues
  `cuStreamWriteValue32`". `wait_eq` "Enqueues `cuStreamWaitValue32`", or the
  64-bit form with `require_i64=True`.
- **E-TS13** (TS-API, TS-COMM, TS-SYNC; the strings). TS-API lists the scope
  strings `gpu` and `sys` and the semantic strings `weak`, `volatile`,
  `relaxed`, `acquire`, `release` and `acq_rel`. It defines none of them, and
  no docstring does. For `T.ld` and `T.st` it shows only the defaults `gpu`
  and `weak`; the other semantic strings are listed for `T.atom_add` and for
  the waits. The docstrings of `ld` and `st` explain the two arguments by the
  instruction level and define no string. The scope `cta` appears in no
  document; the source of `ld` and `st` accepts it.

- **E-TS14** (TS-BUILTIN, docstrings at the pinned commit,
  [lines 1194–1201](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/builtin.py#L1194-L1201)).
  `fence_gpu` documents device scope; `fence_sys` documents system scope and
  cross-GPU visibility within a node. Neither states a memory order. The
  [syntax census](../census/MinimalSyntax.md#tilescale-kernels) records
  `fence_sys` in kernels 5 (specialized allgather reset, `71e7145`) and 21
  (the version-2 DeepEP dispatch candidate, `c0f80cc5`); the latter is not the
  project's version-1 DeepEP target. This is census evidence, not a run.

- **E-TS15** (TS-BUILTIN, line 977; TS9-BUILTIN, line 703; TS-INSTR, line 191;
  docstrings at the pinned commits). `sync_threads(barrier_id=None,
  arrive_count=None)` has the same docstring at both commits, for every form
  of the call: "Synchronize all threads in a block." TS-INSTR lists it as
  "`T.sync_threads([barrier_id, arrive_count])`: Block-wide barrier
  (`__syncthreads()`)." No document says what the two arguments do, that the
  call with arguments waits for `arrive_count` threads only, or that the call
  orders memory accesses. TS-API shows `T.sync_threads()` once, inside the
  sequence of E-TS9. A text search of `TS9:docs/` finds no mention of
  `sync_threads`.
- **E-TS16** (TS9-COMMON, TS9-BUILTIN; names, parameters and docstrings at
  `9ba8a605`). `wait_ne(value, expected, peer=-1)` and `wait_ge(value,
  expected, peer=-1)` have the docstrings "Wait until value != expected" and
  "Wait until value >= expected". They take no scope and no semantics, and neither
  docstring says what `peer` does; a text search of `TS9:docs/` and of
  TS9-DEEPEP finds no mention of the waits. The file
  `docs/distributed_api_reference.md` (TS-API) does not exist at that commit.
  `ld` has the defaults `scope="gpu"` and `sem="weak"`, as TS-API states them
  at `71e7145` (E-TS5).
- **E-TS17** (TS9-DEEPEP, "Implementation Notes", line 190). "Queue semantics:
  senders update `channel_tail_idx` with release semantics; receivers poll
  heads/tails with acquire/volatile loads to ensure visibility across PEs."
  The note gives a purpose. It defines neither `volatile` nor the scope of a
  load.
- **E-TS18** (TS-BUILTIN, line 1016; TS9-BUILTIN, line 1083; TS-INSTR, line
  192; docstrings at the pinned commits). `sync_warp` has the same docstring
  at both commits: "Synchronize all threads in a warp." At `9ba8a605` it
  takes no argument; at `71e7145` it takes an optional `mask`. TS-INSTR lists
  it as "`T.sync_warp([mask])`: Warp-wide barrier (`__syncwarp([mask])`)." No
  document says that the call orders memory accesses, and no text at
  `9ba8a605` names an intrinsic for it.
- **E-TS19** (TS9-BUILTIN, lines 981–997; docstrings at `9ba8a605`).
  `barrier_blocks(barrier)`: "Barrier all blocks at a system-level barrier.
  Compare to sync_blocks, barrier_blocks have an extra system-level fence
  effect". `sync_blocks(barrier)`: "Synchronize all blocks at a system-level
  barrier." The parameter is the same as at `71e7145`; the wording is not
  that of E-TS8, which states a release fence on entry and no acquire fence
  on exit. `st`, `ld` and `put_warp` have the same parameters and defaults at
  both commits (E-TS16 for `ld`; read for the other two on 2026-11-21).

### 4.5 Base Triton

- **E-TR1** (TR-CORE, docstring; TR-API). `atomic_add(pointer, val,
  mask=None, sem=None, scope=None)`: "Performs an atomic add at the memory
  location specified by pointer." "Return the data stored at pointer before
  the atomic operation." `sem`: "Specifies the memory semantics for the
  operation. Acceptable values are "acquire", "release", "acq_rel" (stands for
  "ACQUIRE_RELEASE"), and "relaxed". If not provided, the function defaults to
  using "acq_rel" semantics." `scope`: "Defines the scope of threads that
  observe the synchronizing effect of the atomic operation. Acceptable values
  are "gpu" (default), "cta" (cooperative thread array, thread block), or
  "sys" (stands for "SYSTEM")." No string is defined beyond these glosses. The
  text is the same at `v3.5.1`, at the commit `f797708` that
  Triton-distributed bundles, and on the rendered page for `main` (compared on
  2026-11-11).
- **E-TR2** (TR-SEM, implementation; admitted by the user's decision of
  2026-11-30, #766). `atomic_add` begins with
  `ptr, val, mask = self.atom_red_typechecking_impl(ptr, val, mask, 'add')`
  ([lines 1422–1423](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/semantic.py#L1422-L1423)), and that function casts the operand
  to the pointer's element type:
  `val = self.cast(val, ptr.type.scalar.element_ty)`
  ([line 1329](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/semantic.py#L1329)). The add and its returned value then have the
  element type. Section 1 does not admit implementation code; the user named
  two exceptions, both only for the operand of atomic adds: this row, for its
  line 1329 cast (#766), and E-TR3.
- **E-TR3** (TR-CORE and TR-SEM, implementation; admitted by the user
  (decision af, Q1), 2026-12-01). `atomic_add` first calls
  `val = _semantic.to_tensor(val)` on its operand
  (`core.py` [lines 2347–2352](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/core.py#L2347-L2352)), and `to_tensor` types a
  Python `int` in `[-2**31, 2**31)` as `tl.int32` ([lines 117–132](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/semantic.py#L117-L132)). The
  front end reads a bare integer literal operand of an atomic add this way
  (#766).

### 4.6 Base TileLang

Read on 2026-12-09 for section 5.10 (#1362), from a clone at
`35850c06875bcc84751417982bf7b4d662bafdbc`. Only docstrings and the
programming guide are used (section 1).

- **E-TL1** (TL-BUILTIN, lines 498–507). `mbarrier_arrive(mbarrier,
  cta_id=None)`: "Arrive at memory barrier." `cta_id` is "The peer CTA rank in
  cluster to arrive at. (Only valid for cluster barriers) If not provided, will
  arrive on current CTA's barrier."
- **E-TL2** (TL-BUILTIN, lines 516–527). `mbarrier_expect_tx(mbarrier, tx)`:
  "Set expected transaction count for memory barrier." `tx`: "The expected
  transaction count".
- **E-TL3** (TL-BUILTIN, lines 457–493). `mbarrier_wait_parity(mbarrier,
  parity)`: "Wait for memory barrier parity condition." `parity`: "The parity
  value to wait for". Its example waits `T.mbarrier_wait_parity(mbars[1], ko ^
  1)` with the comment "Producer waits for consumer to finish previous
  iteration", copies, arrives with "Producer signals data ready", and the
  consumer waits with "Consumer waits for producer data". No memory order is
  stated.
- **E-TL4** (TL-COPY, lines 232–283). `tma_copy(src, dst, *, barrier=None,
  cluster_mask=None, leader_scope_threads=None, …)`: "TMA copy with
  user-managed synchronization. For **loads** (global -> shared): issues
  expect_tx + tma_load (no wait). Unlike T.copy() which emits a full
  synchronous TMA sequence (arrive + load + wait), T.tma_copy() emits only the
  producer part (expect_tx + tma_load)." (lines 244–246). The call thus adds an
  expected transaction count and a load, and no arrival; A19 reads the load's
  bytes as counted in the phase and the call as no arrival, so the arrive count
  of root 9's full barriers stays 128. `barrier`: "Required for loads (global ->
  shared). Not needed for stores. The TMA load will arrive at this barrier with
  expected byte count. The user must wait on the same barrier via
  T.mbarrier_wait_parity()." `leader_scope_threads`: "Number of threads in
  each TMA leader-election scope (e.g., 32 for per-warp). Defaults to the
  thread extend in the current context if not specified."
- **E-TL5** (TL-INSTR, line 225). "`T.sync_threads([barrier_id,
  arrive_count])`: Block-wide barrier (`__syncthreads()`)." This is the text
  that D8 asks for: it ties the call without operands to `__syncthreads`.
- **E-TL6** (TL-BUILTIN, lines 963–998). `sync_threads(barrier_id=None,
  arrive_count=None)`: "Synchronize all threads in a block." for every form.
  `named_barrier_arrive(barrier_id, thread_count)`: "CTA named barrier one-sided
  arrive (bar.arrive)", explained against `bar.sync` and ending with "Lowers
  to:" an inline `bar.arrive`. By section 1 such a docstring gives a row
  nothing; `named_barrier_arrive` has no row in section 5.10 under the decision
  of 2026-11-12 of section 2 and owner decision 1 (a) of 2026-12-10 (no kernel
  in scope calls it). The label "out of scope" of section 1 does not apply,
  because it lowers to `bar.arrive`.
- **E-TL7** (TL-INSTR, lines 268–271). "Barriers: `T.alloc_barrier(arrive_count)`.
  Parity ops: `T.mbarrier_wait_parity(barrier, parity)`,
  `T.mbarrier_arrive(barrier)`. Expect tx: `T.mbarrier_expect_tx(...)`". TL-ALLOC
  (lines 193–208): `alloc_barrier(arrive_count)` gives "The number of threads
  that need to arrive at each barrier".
- **E-TL8** (TL-WS, lines 19–38 and 60). `ws = WarpSpecialize`, "Tools to
  construct a warp group frame", with the examples "`T.ws(0) -> if tx < 128`",
  "`T.ws(1) -> if tx >= 128 and tx < 256`", "`T.ws(0, 1) -> …`" and
  "`T.ws(-1) -> runs on every thread, so no condition is emitted`".

## 5. Tables

Row key: section and primitive name. `undocumented` in the `Evidence` column
means that no source of section 1 describes the name. An evidence ID followed
by "(docstring at the pinned commit)" means that the row rests on a docstring
and gets only what that docstring states.

### 5.1 `dl.*`

`dl` is `triton_dist.language`. Source of the names: TD-INIT.

| Primitive | Pattern | Evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- |
| `wait` | b | E-TD1, E-TD2, E-TD3 | TD-SEM, TD-API | documented | `gpu`, `sys`, `acquire` and `release` are read by D5. With `relaxed` or `acq_rel`: A1, clause (a). The comparison relation ("reach") is not stated: W6, read by I4 (D6) |
| `consume_token` | none | E-TD2, E-TD4 | TD-SEM, TD-API | documented | Orders the access after the wait in the same thread |
| `rank` | none | E-TD6 | TD-API, TD-PRIM | documented | |
| `num_ranks` | none | E-TD6 | TD-API, TD-PRIM | documented | |
| `symm_at` | none | E-TD5 | TD-SEM, TD-API | documented | An address on the given rank. A load or store through it is a plain Triton access |
| `notify` | b | E-TD2, E-TD3, E-TD11 | TD-SEM, TD-API, TD-T01 | named assumption (A2) | Atomicity, scope and ordering of the signal write are not stated. The user accepted A2 on 2026-11-12 |
| `simt_exec_region` | none | E-TD9 | TD-API | documented | |
| `extract` | none | E-TD9 | TD-API | documented | |
| `insert` | none | E-TD9 | TD-API | documented | |
| `vector` | none | E-TD9 | TD-API | documented | |
| `make_vector` | none | E-TD9 | TD-API | documented | |
| `zeros_vector` | none | E-TD9 | TD-API | documented | |
| `ld_vector` | a | E-TD1, E-TD8, E-TD16 | TD-SEM, TD-API, TD-LEC | documented | One load per element. Strings as for `ld` of 5.4. The CUDA default for both arguments is the empty string: W1 |
| `st_vector` | a | E-TD1, E-TD8, E-TD16 | TD-SEM, TD-API, TD-LEC | documented | One store per element. Strings as for `st` of 5.4. The CUDA default for both arguments is the empty string: W1 |
| `SMEM_GENERIC_POINTER_ADDR_SPACE` | none | undocumented | TD-SMEM | weakest (W3) | A constant |
| `SharedMemoryDesc` | none | E-TD12 (docstring at the pinned commit) | TD-SMEM | documented | A handle type |
| `allocate_smem` | none | E-TD12 (docstring at the pinned commit) | TD-SMEM | documented | Block-local memory |
| `smem_index` | none | E-TD12 (docstring at the pinned commit) | TD-SMEM | documented | |
| `smem_load` | a | E-TD12 (docstring at the pinned commit) | TD-SMEM | documented | A plain load of block-local memory |
| `smem_store` | a | E-TD12 (docstring at the pinned commit) | TD-SMEM | documented | A plain store to block-local memory |
| `smem_get_ptr` | none | E-TD12 (docstring at the pinned commit) | TD-SMEM | documented | |
| `get_smem_shared_address_u32` | none | E-TD12 (docstring at the pinned commit) | TD-SMEM | documented | |
| `smem_dealloc` | none | E-TD12 (docstring at the pinned commit) | TD-SMEM | documented | |
| `tma` | none | E-TD13 (docstring at the pinned commit) | TD-TMA | weakest (W4) | A submodule; its names are in 5.2 |
| `extern_call` | none | E-TD9 | TD-API | weakest (W6) | The effect of the callee is not stated; a direct call is not modelled |

### 5.2 `dl.tma.*`

Source of the names: `TD:python/triton_dist/language/tma/__init__.py`. No
tutorial 01–08 uses this module.

| Primitive | Pattern | Evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- |
| `create_tmap_2d` | a | E-TD13 (docstring at the pinned commit) | TD-TMA | weakest (W4) | Callees are in `tma_language.py`, not covered here |
| `tmap_update_address` | a | E-TD13 (docstring at the pinned commit) | TD-TMA | weakest (W4) | As above |
| `PipelineState` | none | E-TD13 (docstring at the pinned commit) | TD-TMA | documented | A value: stage index and phase |
| `TmaPipeline` | c | E-TD13 (docstring at the pinned commit) | TD-TMA | weakest (W4) | Transfers within one GPU; callees not covered here |
| `store_and_wait` | c | E-TD13 (docstring at the pinned commit) | TD-TMA | weakest (W4) | As above |

### 5.3 `libshmem_device.*`

Source of the names: TD-SH; of the bound NVSHMEM routine names: TD-SHC. The
front-end statement for every documented row is E-TD7. `—` in the `Bound
routine` column means that the CUDA back end has no definition.

| Primitive | Pattern | Bound routine | Evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- | --- |
| `set_rocshmem_ctx` | none | — | E-TD15 (docstring at the pinned commit) | TD-SH | out of scope | ROCSHMEM only |
| `my_pe` | none | `nvshmem_my_pe` | E-NV19 | NV-SETUP, TD-API | documented | |
| `n_pes` | none | `nvshmem_n_pes` | E-NV19 | NV-SETUP, TD-API | documented | |
| `team_my_pe` | none | `nvshmem_team_my_pe` | E-NV19 | NV-TEAM, TD-API | documented | |
| `team_n_pes` | none | `nvshmem_team_n_pes` | E-NV19 | NV-TEAM, TD-API | documented | |
| `int_p` | c | `nvshmem_int_p` | E-NV7 | NV-RMA, TD-PRIM | documented | Complete only after `quiet` |
| `remote_ptr` | none | `nvshmem_ptr` | E-NV17, E-NV12 | NV-SETUP, TD-API | documented | An access through the address is a plain load or store |
| `remote_mc_ptr` | none | `nvshmemx_mc_ptr` | E-NV18 | NV-SETUP, TD-API | documented | The address only; the operations on it are rows of 5.4 |
| `barrier_all` | b | `nvshmem_barrier_all` | E-NV13, E-NV15 | NV-COLL, NV-MM, TD-API | documented | |
| `barrier_all_vec` | b | — | E-TD15 (docstring at the pinned commit) | TD-SH | out of scope | ACLSHMEM only |
| `barrier_all_block` | b | `nvshmemx_barrier_all_block` | E-NV13, E-NV15, E-NV16 | NV-COLL, NV-OVER, TD-API | documented | Every thread of the block calls it |
| `barrier_all_warp` | b | `nvshmemx_barrier_all_warp` | E-NV13, E-NV15, E-NV16 | NV-COLL, NV-OVER, TD-API | documented | Every thread of the warp calls it |
| `barrier_all_wave` | b | — | undocumented | TD-SH | out of scope | |
| `barrier_all_wg` | b | — | undocumented | TD-SH | out of scope | |
| `barrier` | b | `nvshmem_barrier` | E-NV13, E-NV15 | NV-COLL, TD-API | documented | Over a team |
| `barrier_vec` | b | — | E-TD15 (docstring at the pinned commit) | TD-SH | out of scope | ACLSHMEM only |
| `barrier_block` | b | `nvshmemx_barrier_block` | E-NV13, E-NV15, E-NV16 | NV-COLL, NV-OVER | documented | |
| `barrier_warp` | b | `nvshmemx_barrier_warp` | E-NV13, E-NV15, E-NV16 | NV-COLL, NV-OVER | documented | |
| `sync_all` | b | `nvshmem_sync_all` | E-NV14 | NV-COLL, TD-API | documented | Does not complete remote updates |
| `sync_all_block` | b | `nvshmemx_sync_all_block` | E-NV14, E-NV16 | NV-COLL, NV-OVER, TD-PRIM | documented | |
| `sync_all_warp` | b | `nvshmemx_sync_all_warp` | E-NV14, E-NV16 | NV-COLL, NV-OVER, TD-PRIM | documented | |
| `sync` | b | `nvshmem_sync` | E-NV14 | NV-COLL | documented | Defined by the CUDA back end only; not reachable as `libshmem_device.sync` |
| `team_sync_block` | b | `nvshmemx_team_sync_block` | E-NV14, E-NV16 | NV-COLL, NV-OVER | documented | |
| `team_sync_warp` | b | `nvshmemx_team_sync_warp` | E-NV14, E-NV16 | NV-COLL, NV-OVER | documented | |
| `quiet` | b | `nvshmem_quiet` | E-NV2, E-NV3 | NV-ORD, TD-API | documented | Completes the caller's operations; grants no notification guarantee (E-NV2 and W6). Not relied on: the flush routines (E-NV23, added in 3.7.0). Absent from 3.6.5, not relied on: the GPU-thread note (E-NV22) |
| `quiet_pe` | b | — | undocumented | TD-SH | out of scope | |
| `fence` | a | `nvshmem_fence` | E-NV1, E-NV3 | NV-ORD, TD-API | documented | Orders delivery per target PE; non-blocking operations are not ordered (decision D1). Absent from 3.6.5, not relied on: the GPU-thread note (E-NV22) |
| `getmem_nbi_block` | c | `nvshmemx_getmem_nbi_block` | E-NV6, E-NV16 | NV-RMA, NV-OVER, TD-API | documented | Complete after `quiet` |
| `getmem_block` | c | `nvshmemx_getmem_block` | E-NV6, E-NV16 | NV-RMA, NV-OVER, TD-API | documented | Complete at return |
| `getmem_nbi_warp` | c | `nvshmemx_getmem_nbi_warp` | E-NV6, E-NV16 | NV-RMA, NV-OVER, TD-API | documented | Complete after `quiet` |
| `getmem_warp` | c | `nvshmemx_getmem_warp` | E-NV6, E-NV16 | NV-RMA, NV-OVER, TD-API | documented | Complete at return |
| `getmem_nbi` | c | `nvshmem_getmem_nbi` | E-NV6 | NV-RMA, TD-API | documented | Complete after `quiet` |
| `getmem_nbi_wave` | c | — | undocumented | TD-SH | out of scope | |
| `getmem_nbi_wg` | c | — | undocumented | TD-SH | out of scope | |
| `getmem` | c | `nvshmem_getmem` | E-NV6 | NV-RMA, TD-API | documented | Complete at return |
| `getmem_wave` | c | — | undocumented | TD-SH | out of scope | |
| `getmem_wg` | c | — | undocumented | TD-SH | out of scope | |
| `putmem_block` | c | `nvshmemx_putmem_block` | E-NV4, E-NV16 | NV-RMA, NV-OVER, TD-API | documented | Delivered only after `quiet` or a barrier |
| `putmem_nbi_block` | c | `nvshmemx_putmem_nbi_block` | E-NV5, E-NV16 | NV-RMA, NV-OVER, TD-API | documented | Complete after `quiet` |
| `putmem_warp` | c | `nvshmemx_putmem_warp` | E-NV4, E-NV16 | NV-RMA, NV-OVER, TD-API | documented | As `putmem_block` |
| `putmem_nbi_warp` | c | `nvshmemx_putmem_nbi_warp` | E-NV5, E-NV16 | NV-RMA, NV-OVER, TD-API | documented | Complete after `quiet` |
| `putmem` | c | `nvshmem_putmem` | E-NV4 | NV-RMA, TD-API | documented | As `putmem_block` |
| `putmem_wave` | c | — | undocumented | TD-SH | out of scope | |
| `putmem_wg` | c | — | undocumented | TD-SH | out of scope | |
| `putmem_nbi` | c | `nvshmem_putmem_nbi` | E-NV5 | NV-RMA, TD-API | documented | Complete after `quiet` |
| `putmem_nbi_wave` | c | — | undocumented | TD-SH | out of scope | |
| `putmem_nbi_wg` | c | — | undocumented | TD-SH | out of scope | |
| `putmem_signal_nbi` | c | `nvshmem_putmem_signal_nbi` | E-NV9, E-NV12 | NV-SIG, TD-PRIM | documented | The signal completes its own payload only |
| `putmem_signal` | c | `nvshmem_putmem_signal` | E-NV8, E-NV12 | NV-SIG, TD-PRIM | documented | As above |
| `putmem_signal_nbi_block` | c | `nvshmemx_putmem_signal_nbi_block` | E-NV9, E-NV12, E-NV16 | NV-SIG, NV-OVER, TD-API | documented | As above |
| `putmem_signal_block` | c | `nvshmemx_putmem_signal_block` | E-NV8, E-NV12, E-NV16 | NV-SIG, NV-OVER, TD-API | documented | As above |
| `putmem_signal_nbi_warp` | c | `nvshmemx_putmem_signal_nbi_warp` | E-NV9, E-NV12, E-NV16 | NV-SIG, NV-OVER, TD-PRIM | documented | As above |
| `putmem_signal_warp` | c | `nvshmemx_putmem_signal_warp` | E-NV8, E-NV12, E-NV16 | NV-SIG, NV-OVER, TD-PRIM | documented | As above |
| `putmem_signal_wave` | c | — | undocumented | TD-SH | out of scope | |
| `putmem_signal_wg` | c | — | undocumented | TD-SH | out of scope | |
| `putmem_signal_nbi_wave` | c | — | undocumented | TD-SH | out of scope | |
| `putmem_signal_nbi_wg` | c | — | undocumented | TD-SH | out of scope | |
| `signal_op` | b | `nvshmemx_signal_op` | E-NV10, E-NV12 | NV-SIG, TD-API | documented | Atomic `set` or `add`; `set` is monotone only under the obligation of S2.4. Not relied on: counted signals (E-NV24, added in 3.8.0) |
| `signal_wait_until` | b | `nvshmem_signal_wait_until` | E-NV11, E-NV12, E-NV21, E-NV32 | NV-SYNC, NV-FAQ, NV-USE, TD-API | documented | The word may be written by signal operations only. Reads of local symmetric memory after the return: decision D9, with the writer side by its own row. Not relied on: counted signals (E-NV24, added in 3.8.0). A fix of 3.8.0 concerns visibility after this wait (E-NV25; section 10, item 3) |
| `uint64_wait_until_equals` | b | — | undocumented | TD-SH | out of scope | |
| `ulong_put_signal` | c | — | undocumented | TD-SH | out of scope | |
| `broadcastmem` | c | — | undocumented | TD-SH | out of scope | |
| `broadcastmem_warp` | c | — | undocumented | TD-SH | out of scope | |
| `broadcastmem_block` | c | `nvshmemx_broadcastmem_block` | E-NV20, E-NV16 | NV-COLL, NV-OVER, TD-API | documented | Collective; `dest` updated on the local PE at return |
| `broadcast` | c | `nvshmem_TYPENAME_broadcast` | E-NV20 | NV-COLL | documented | As above |
| `broadcast_warp` | c | `nvshmemx_TYPENAME_broadcast_warp` | E-NV20, E-NV16 | NV-COLL, NV-OVER | documented | As above |
| `broadcast_block` | c | `nvshmemx_TYPENAME_broadcast_block` | E-NV20, E-NV16 | NV-COLL, NV-OVER | documented | As above |
| `fcollectmem` | c | — | undocumented | TD-SH | out of scope | |
| `fcollectmem_warp` | c | — | undocumented | TD-SH | out of scope | |
| `fcollectmem_block` | c | — | undocumented | TD-SH | out of scope | Listed in TD-API, but the CUDA back end does not define it |
| `fcollect` | c | `nvshmem_TYPENAME_fcollect` | E-NV20 | NV-COLL | documented | Collective; `dest` updated on the local PE at return |
| `fcollect_warp` | c | `nvshmemx_TYPENAME_fcollect_warp` | E-NV20, E-NV16 | NV-COLL, NV-OVER | documented | As above |
| `fcollect_block` | c | `nvshmemx_TYPENAME_fcollect_block` | E-NV20, E-NV16 | NV-COLL, NV-OVER | documented | As above |
| `putmem_rma` | c | `nvshmemi_transfer_rma_put` | undocumented | TD-SHC | weakest (W5) | The bound routine is internal to NVSHMEM and absent from its API documentation |
| `putmem_rma_block` | c | `nvshmemi_transfer_rma_put_block` | undocumented | TD-SHC | weakest (W5) | As above |
| `putmem_rma_warp` | c | `nvshmemi_transfer_rma_put_warp` | undocumented | TD-SHC | weakest (W5) | As above |
| `putmem_rma_nbi` | c | `nvshmemi_transfer_rma_put_nbi` | undocumented | TD-SHC | weakest (W5) | As above |
| `putmem_rma_nbi_block` | c | `nvshmemi_transfer_rma_put_nbi_block` | undocumented | TD-SHC | weakest (W5) | As above |
| `putmem_rma_nbi_warp` | c | `nvshmemi_transfer_rma_put_nbi_warp` | undocumented | TD-SHC | weakest (W5) | As above |
| `putmem_signal_rma` | c | `nvshmemi_transfer_put_signal` | undocumented | TD-SHC | weakest (W5) | As above |
| `putmem_signal_rma_nbi` | c | `nvshmemi_transfer_put_signal_nbi` | undocumented | TD-SHC | weakest (W5) | As above |
| `putmem_signal_rma_warp` | c | `nvshmemi_transfer_put_signal_warp` | undocumented | TD-SHC | weakest (W5) | As above |
| `putmem_signal_rma_nbi_warp` | c | `nvshmemi_transfer_put_signal_nbi_warp` | undocumented | TD-SHC | weakest (W5) | As above |
| `putmem_signal_rma_block` | c | `nvshmemi_transfer_put_signal_block` | undocumented | TD-SHC | weakest (W5) | As above |
| `putmem_signal_rma_nbi_block` | c | `nvshmemi_transfer_put_signal_nbi_block` | undocumented | TD-SHC | weakest (W5) | As above |
| `team_translate_pe` | none | `nvshmem_team_translate_pe` | E-NV19 | NV-TEAM | documented | |

### 5.4 `language_extra`

The first 13 rows are the names of the generic module
`TD:python/triton_dist/language/extra/language_extra.py`, which TD-API
documents. The other 40 exist only in the CUDA back end (TD-LEC) and no
document describes them; the one docstring among them states no guarantee
(E-TD14). `asm` in the `Note` column means that the source
defines the helper with inline assembly, which is the condition of the hard
constraint on undocumented helpers.

| Primitive | Pattern | Evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- |
| `tid` | none | E-TD8 | TD-API | documented | |
| `atomic_cas` | a | E-TD1, E-TD8 | TD-SEM, TD-API | named assumption (A1) | Clause (b): no document states the return value. The update with `gpu`, `sys`, `acquire` or `release` is read by D5; with `cta`, `relaxed` or `acq_rel` by clause (a) |
| `atomic_add` | a | E-TD1, E-TD8, E-TD14 (docstring at the pinned commit), E-TD16 | TD-SEM, TD-API, TD-LEC | named assumption (A1) | Clause (b): the docstring says only "the result of atomic_add". Strings as for `atomic_cas`. The CUDA default semantic is `relaxed`: clause (a) |
| `__syncthreads` | b | E-TD8, E-CU7 | TD-API, CU-PG | documented | A barrier phase of one thread block. The order between the memory accesses before and after it: D8 |
| `ld` | a | E-TD1, E-TD8, E-TD16 | TD-SEM, TD-API, TD-LEC | documented | With `gpu`, `sys`, `acquire` or `release`: D5. With `cta`, `relaxed` or `acq_rel`: A1, clause (a). The CUDA default semantic is `relaxed`, so a call without a semantic needs clause (a) |
| `st` | a | E-TD1, E-TD8, E-TD16 | TD-SEM, TD-API, TD-LEC | documented | As `ld` |
| `ld_vector` | a | E-TD1, E-TD8, E-TD16 | TD-SEM, TD-API, TD-LEC | documented | The same primitive as `dl.ld_vector` |
| `st_vector` | a | E-TD1, E-TD8, E-TD16 | TD-SEM, TD-API, TD-LEC | documented | The same primitive as `dl.st_vector` |
| `pack` | none | E-TD8 | TD-API | documented | |
| `unpack` | none | E-TD8 | TD-API | documented | |
| `threads_per_warp` | none | E-TD8 | TD-API | documented | |
| `num_threads` | none | E-TD8 | TD-API | documented | |
| `num_warps` | none | E-TD8 | TD-API | documented | |
| `tl_type_to_ptx_suffix` | none | undocumented | TD-LEC | weakest (W3) | A compile-time helper |
| `__fence` | a | undocumented | TD-LEC | weakest (W2) | asm; a fence with no documented effect |
| `tma_sync` | b | undocumented | TD-LEC | weakest (W2) | asm |
| `load_v4_u32` | a | undocumented | TD-LEC | weakest (W1) | asm |
| `load_v4_b32` | a | undocumented | TD-LEC | weakest (W1) | asm; its scope and semantic arguments give nothing |
| `load_v4_s32` | a | undocumented | TD-LEC | weakest (W1) | asm |
| `load_v2_b64` | a | undocumented | TD-LEC | weakest (W1) | asm |
| `st_v4_u32` | a | undocumented | TD-LEC | weakest (W1) | asm |
| `st_v4_b32` | a | undocumented | TD-LEC | weakest (W1) | asm; its scope and semantic arguments give nothing |
| `st_v2_u32` | a | undocumented | TD-LEC | weakest (W1) | asm |
| `multimem_st_b64` | a | undocumented | TD-LEC | weakest (W1) | asm; a plain store to the replica on every PE of the team |
| `multimem_st_b32` | a | undocumented | TD-LEC | weakest (W1) | As above |
| `multimem_st_v2` | a | undocumented | TD-LEC | weakest (W1) | As above |
| `multimem_st_v4` | a | undocumented | TD-LEC | weakest (W1) | As above |
| `multimem_st_p_b32` | a | undocumented | TD-LEC | weakest (W1) | As above |
| `multimem_ld_reduce_p_v4` | a | undocumented | TD-LEC | weakest (W1) | asm; a plain load of every replica; the combined value is unspecified |
| `multimem_ld_reduce_v4` | a | undocumented | TD-LEC | weakest (W1) | As above. Its docstring at the pinned commit names an instruction and states no guarantee (E-TD14) |
| `laneid` | none | undocumented | TD-LEC, CU-PG | named assumption (A16) | Opt-in under A16 (`warpPremise := some _`); default M7 remains weakest (W3). Reads PTX register `%laneid` (`language_extra.py:492`) |
| `ntid` | none | undocumented | TD-LEC | weakest (W3) | |
| `red_release` | a | undocumented | TD-LEC | weakest (W2) | asm; a plain read-modify-write |
| `arrive_inc` | b | undocumented | TD-LEC | weakest (W4) | Triton source; calls `__syncthreads` and `red_release` |
| `arrive_inc_asm` | a | undocumented | TD-LEC | weakest (W2) | asm; a plain read-modify-write |
| `ld_b32` | a | undocumented | TD-LEC | weakest (W1) | |
| `ld_acquire` | a | undocumented | TD-LEC | weakest (W1) | Despite its name no acquire is assumed (section 9, item 10) |
| `st_b32` | a | undocumented | TD-LEC | weakest (W1) | |
| `atomic_add_per_warp` | a | undocumented | TD-LEC | weakest (W4) | Triton source; calls `atomic_add` |
| `wait_eq` | b | undocumented | TD-LEC | weakest (W4) | Triton source; calls `ld_acquire` and `__syncthreads` |
| `__shfl_sync_with_mode_i32` | none | undocumented | TD-LEC | weakest (W3) | asm |
| `__shfl_sync_i32` | none | undocumented | TD-LEC, CU-PG | named assumption (A16) | Opt-in under A16 (`warpPremise := some _`); default M7 remains weakest (W4). Inline PTX `shfl.sync.idx.b32` (clamp 31) |
| `__shfl_up_sync_i32` | none | undocumented | TD-LEC, CU-PG | named assumption (A16) | Opt-in under A16 (`warpPremise := some _`); default M7 remains weakest (W4). Inline PTX `shfl.sync.up.b32` (clamp 0) |
| `__shfl_down_sync_i32` | none | undocumented | TD-LEC | weakest (W4) | Triton source |
| `__shfl_xor_sync_i32` | none | undocumented | TD-LEC | weakest (W4) | Triton source |
| `__ballot_sync` | none | undocumented | TD-LEC | weakest (W3) | asm |
| `globaltimer_lo` | none | undocumented | TD-LEC | weakest (W3) | asm |
| `globaltimer_hi` | none | undocumented | TD-LEC | weakest (W3) | asm |
| `globaltimer` | none | undocumented | TD-LEC | weakest (W3) | asm |
| `smid` | none | undocumented | TD-LEC | weakest (W3) | asm |
| `membar` | a | undocumented | TD-LEC | weakest (W2) | asm; a fence with no documented effect |
| `fence` | a | undocumented | TD-LEC | weakest (W2) | asm; not `libshmem_device.fence` |
| `pack_b32_v2` | none | undocumented | TD-LEC | weakest (W3) | asm; a pure value |

### 5.5 TileScale, kernel side

The names are used as `T.<name>` in kernel code. NVSHMEM documentation does
not apply to any row (E-TS1). Every row is at `71e7145`; a call of the DeepEP
version 1 port at `9ba8a605` is read by the row of the same name through A10.

| Primitive | Pattern | Evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- |
| `fence_gpu` | a | E-TS14 (docstring at the pinned commit) | TS-BUILTIN | weakest (W6) | Device scope is stated; no memory order, hence no ordering/synchronization edge is granted |
| `fence_sys` | a | E-TS14 (docstring at the pinned commit) | TS-BUILTIN | weakest (W6) | System scope is stated; no memory order, hence no ordering/synchronization edge is granted |
| `get_rank` | none | E-TS2 | TS-API | documented | |
| `get_num_ranks` | none | E-TS2 | TS-API | documented | |
| `put_warp` | a | E-TS1, E-TS3 | TS-API, TS-COMM | weakest (W1) | The address remapping is documented; the access is not |
| `get_warp` | a | E-TS1, E-TS3 | TS-API, TS-COMM | weakest (W1) | As above |
| `put_block` | a | E-TS1, E-TS3 | TS-API, TS-COMM | weakest (W1) | As above |
| `get_block` | a | E-TS1, E-TS3 | TS-API, TS-COMM | weakest (W1) | As above |
| `ld` | a | E-TS5, E-TS13 | TS-API, TS-COMM | named assumption (A1) | Clause (c), for every string: `gpu`, `sys`, `acquire`, `relaxed`. With `weak` (the default), `volatile`, `cta` or `nc=True`: W1. In the DeepEP version 1 port, A7 covers `volatile`; in the pinned intranode directory, A11 covers `scope="cta"` with `sem="acquire"`. |
| `st` | a | E-TS5, E-TS13 | TS-API, TS-COMM | named assumption (A1) | Clause (c), for every string: `gpu`, `sys`, `release`, `relaxed`. With `weak` (the default), `volatile` or `cta`: W1, except for the A11 release stores with `scope="cta"` in the pinned DeepEP version 1 intranode directory. |
| `atom_add` | a | E-TS5, E-TS13 | TS-API, TS-COMM | named assumption (A1) | Clause (c), for every string: `gpu`, `sys`, `relaxed`, `acquire`, `release`, `acq_rel`. The return value is documented (docstring at the pinned commit) |
| `wait_eq` | b | E-TS6, E-TS13 | TS-API, TS-SYNC | named assumption (A1) | Clause (c), for every string: `gpu`, `sys`, `acquire`. With `volatile`: a poll by plain loads (W1) |
| `wait_ne` | b | E-TS6 | TS-API, TS-SYNC | named assumption (A1) | As above. The call of the DeepEP version 1 port at `9ba8a605`, which has no scope and no semantics: A6; its `peer` argument: A10 |
| `wait_ge` | b | E-TS6 | TS-API, TS-SYNC | named assumption (A1) | As above. The call of the DeepEP version 1 port at `9ba8a605`, which has no scope and no semantics: A6; its `peer` argument: A10 |
| `wait_le` | b | E-TS6 | TS-API, TS-SYNC | named assumption (A1) | As above |
| `wait_gt` | b | E-TS6 | TS-API, TS-SYNC | named assumption (A1) | As above |
| `wait_lt` | b | E-TS6 | TS-API, TS-SYNC | named assumption (A1) | As above |
| `init_barrier_gpu` | b | E-TS7 | TS-API, TS-SYNC | weakest (W6) | The counter protocol and any memory ordering are not stated |
| `arrive_barrier_gpu` | b | E-TS7 | TS-API, TS-SYNC | weakest (W6) | As above |
| `wait_barrier_gpu` | b | E-TS7 | TS-API, TS-SYNC | weakest (W6) | As above |
| `sync_barrier_gpu` | b | E-TS7 | TS-API, TS-SYNC | weakest (W6) | As above |
| `barrier_blocks` | b | E-TS7, E-TS8 (docstring at the pinned commit) | TS-API, TS-SYNC | documented | A rendezvous with a release at system scope on entry and no acquire on exit |
| `sync_blocks` | b | E-TS7, E-TS8 (docstring at the pinned commit) | TS-API, TS-SYNC | documented | A rendezvous with no memory ordering |
| `multimem_ld_reduce` | a | E-TS9 | TS-API, TS-MM | weakest (W1) | A plain load of every replica; the order of the reduction is unspecified |
| `multimem_st` | a | E-TS9 | TS-API, TS-MM | weakest (W1) | A plain store to every replica |
| `multimem_red` | a | E-TS9 | TS-API, TS-MM | weakest (W1) | A plain read-modify-write of every replica |
| `multimem_tma_store` | c | E-TS9 | TS-API, TS-MM | weakest (W6) | The local sequence is documented; visibility at other ranks is not |
| `multimem_signal` | b | E-TS9 | TS-API, TS-MM | weakest (W2) | A plain store to every replica of the signal |
| `multimem_signal_add` | b | E-TS9 | TS-API, TS-MM | weakest (W2) | A plain read-modify-write of every replica |
| `copy` | a | E-TS3 | TS-API, TS-COPY | weakest (W1) | Row for the `src_pe` and `dst_pe` arguments; the local copy is base TileLang |
| `tma_copy` | c | E-TS3, E-TS4, E-TS10 | TS-API, TS-COPY | weakest (W6) | Completion by the user's wait is documented; visibility at the remote rank is not |
| `atomic_add` | a | E-TS11 (docstring at the pinned commit) | TS-ATOM | weakest (W6) | Row for `dst_pe`. Atomic, but no scope is stated |
| `atomic_addx2` | a | E-TS11 (docstring at the pinned commit) | TS-ATOM | weakest (W6) | As above |

### 5.6 TileScale, host side

Source of the names: `TS:tilelang/distributed/host.py`.

| Primitive | Pattern | Evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- |
| `set_signal` | b | E-TS12 | TS-API | weakest (W6) | A stream-ordered write of a 32-bit word; atomicity and ordering are not stated |
| `wait_eq` | b | E-TS12 | TS-API | weakest (W6) | A stream-ordered wait; what it makes visible is not stated |

### 5.7 Further names of the tutorials in scope

The user decided on 2026-11-12 to add these three names. The first two are
host functions of `triton_dist.kernels.common_ops` (tutorials 06 and 07); the
third is base Triton (tutorial 08).

| Primitive | Pattern | Evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- |
| `common_ops.set_signal` | b | E-TD17 | TD-KCO, TD-T07 | weakest (W2) | Host side. No document describes it, and the bound driver routine is outside the sources of section 1. A plain store of the signal word, with no ordering after the copy enqueued before it. Consequence: I6 |
| `common_ops.wait_eq` | b | E-TD17 | TD-KCO, TD-T07 | weakest (W1) | Host side, as above. A poll by plain loads; its return creates no synchronization edge |
| `tl.atomic_add` | a | E-TR1 (docstring at the pinned commit), E-TD18 | TR-CORE, TR-API, TD-T08 | named assumption (A1) | Atomicity and the return of the previous value are documented. Clause (d), for every string: Triton lists them and defines none, also not `release` and `gpu` of tutorial 08. Without `sem` the default is `acq_rel` |

### 5.8 Common helpers used by K-M

These names are used by the [MoE inventory](MoEInventory.md#per-function-census-observed-calls). Their source is TD-KCO at the existing pin; implementation text is not documentation of an additional guarantee.

The callee docstrings are lower-ranked front-end evidence: [unsafe_barrier_on_this_grid L62–64](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L62-L64) says "triton implementation of cooperative_group::thid_grid().sync()" (the source spells `thid_grid`); [cooperative_barrier_on_this_grid L110–112](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L110-L112) says "triton implementation of cooperative_group::this_grid().sync()". Both add: "WARNING: use with care. better launch triton with launch_cooperative_grid=True to throw an explicit error instead of hang without notice." Neither states an ordering contract. The user decided on 2026-11-21 to register the rendezvous and the order as a named assumption (A9).

| Primitive | Pattern | Stated guarantee / evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- |
| `common_ops.barrier_all_intra_node_atomic_cas_block` | b | [Docstring L155–157](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L155-L157) requires atomic support and warns against PCIe memory lacking atomic reads/writes; no ordering/rendezvous contract is stated | TD-KCO | weakest (W4) | [Front-end helper L154–168](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L168); each callee retains its existing row, including A1(b) for atomic_cas. The helper adds no guarantee. Its two spin loops are read by A3 and its `__syncthreads` by D8; the hardware requirement of its docstring is the platform property of A8 (decision of 2026-11-13) |
| `common_ops.barrier_on_this_grid` | b | undocumented; [no docstring at L138–142](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L138-L142) | TD-KCO | named assumption (A9) | Front-end wrapper; the cooperative/unsafe callees have the quoted docstrings above but no rows in this inventory. In a kernel launched as a cooperative grid the call is a rendezvous of all blocks of the launch that orders their accesses (A9, decision of 2026-11-21). Outside such a launch nothing is assumed, and W4 applies as before: the semantics of the body, with no guarantee added. No callee row is added |
| `common_ops.next_power_of_2` | none | undocumented; [no docstring at L270–272](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L270-L272) | TD-KCO | weakest (W3) | Compile-time value helper; no memory event and an unspecified result under W3. Its call to base Triton does not supply a documented contract in this inventory |

### 5.9 NVSHMEM host, on stream

**Status: supported by a documentation example and the implementation**
(decision of 2026-12-03, [#721](https://github.com/VeriInfra-Lab/VeriTile-2/issues/721)).
The example is E-NV29; the implementation reading is in the Basis field. The
row is counted in sections 2 and 8. Approved by the user on 2026-12-07 (answers
Q1–Q5) and signed on 2026-12-08 (§5.9 sign package; decision lists bh and cu):
the table below, and the lowering
[`VeriTile/Dist/HostBarrier.lean`](../../VeriTile/Dist/HostBarrier.lean) through the
roots `Call.plan`, `Call.RunAdmitted`, `counter_disjoint` and
`Call.Admitted.pairs_only_own_rank` in `FrozenStatements.tsv`. Its
tests are in [`tests/lean/dist/HostBarrier.lean`](../../tests/lean/dist/HostBarrier.lean)
and, for precondition (d), the `.global` reach gap and the delivery-wait route,
[`tests/lean/dist/HostBarrierPrefix.lean`](../../tests/lean/dist/HostBarrierPrefix.lean).
The table as signed on 2026-12-08 admitted one call per barrier agent; the
repeated-call text and the roots `Call.RunsPlanAt`, `Call.RunAdmittedSeq` and
`Call.singleton_iff` were added and signed on 2026-12-18 (#1274, #2057).

| Field | Text |
| --- | --- |
| Name | `host_barrier_on_stream` |
| Primitive | `nvshmem.core.barrier(TEAM_WORLD, stream)`, which calls `nvshmemx_barrier_on_stream(team, stream)`. [T06:398](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L398) calls it through `nvshmem_barrier_all_on_stream(stream)` ([utils:304–306](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L304-L306)). |
| Pattern | b |
| Semantics | When the barrier returns on PE d, every unsignalled transfer issued by any PE k of the team, whose issuing work is stream-ordered before k's barrier, is complete at its destination. Visibility holds at the destination PE's own objects only (D2, E-NV15). The barrier returns only after every team PE has called it. For repeated calls: the j-th call (j as in Preconditions) on PE d returns only after every team PE has made its j-th call, and every unsignalled transfer issued by any PE k of the team, whose issuing work is stream-ordered before k's j-th barrier, is complete at its destination when d's j-th call returns. |
| Preconditions | (a) The put and the barrier are on the same stream, with the put first. In the documentation example (E-NV29) the kernel that puts and the barrier are submitted to one stream in that order. The model also counts work joined into the barrier's stream before the barrier, transitively, by a B3(b) join (`same_rank_stream_join_order`): it is then stream-ordered before the barrier on that stream. This extension rests on the registered B3(b) row `same_rank_stream_join_order` (#768), not on E-NV29, whose example shows only direct submission to one stream. At T06, the join at 376 puts K12 (366) into the prefix of 398. (b) Every PE of the team executes this barrier. (c) Only the target PE itself is guaranteed to see the update: no visibility claim is made for any other PE (D2, E-NV15). (d) Only the barrier agent's own program issues events as the agent; until it has issued its rendezvous arrive, each PE's barrier agent issues only the events of its plan, in order and as their actor, and its segments access no cell (`Call.RunsPlanFirst`; for the team, `Call.TeamRunsPlanFirst`; owner decision of 2026-12-06, guard (B2), [#1181](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1181)). The model's rendezvous edge orders every happens-before predecessor of an arrive, whatever its kind; (d) keeps B3(b) marks, copy-engine writes and plain stores off the barrier agent before its arrive. Occurrences after the arrive, such as a B3(b) release after the rendezvous wait, are not restricted. (d) counts the agent's events from the start of the history, so it constrains only the first barrier call per agent; `Call.RunAdmitted` therefore admits one call per proxy agent per history. For repeated calls, j is the index of a barrier call among all on-stream barrier calls of the same agent on the host counter in the modelled history, counted from the history's start; it is not the index of the source function call that contains the barrier. The host counter starts at zero (`initialCount = 0`, required by `RosterDiscipline` and `RoundEdge`), so the modelled history starts before the counter's first arrival: a result cannot start it in the middle of a run on a shared host counter, and states which barrier calls it contains (for tutorial 08 on one node, from program start: RS:167, T08:505, RS:828 once per `gemm_rs_multi_node` call, with RS:608 per node on the full mesh, then T08:514). (dⱼ) applies to each call j ≥ 1: between the agent's departure from its (j−1)-th call (the start of the history for j = 1) and its j-th arrive, the agent issues only the events of its j-th plan, in order and as their actor, and its segments access no cell (`Call.RunsPlanAt`). (dⱼ) keeps (d)'s first clause for the whole history. For repeated calls, the sentence on occurrences after the arrive holds, apart from the arrive rule below, only between a call's arrive and its departure and after the last call's arrive: a B3(b) release by the agent after a call that is not the last is not admitted. The admission of a sequence of calls is `Call.RunAdmittedSeq`: for every j, `Call.TeamAdmitted` of the j-th team call list and (dⱼ); one proxy agent per rank, the same in every call, so that the host counter's rendezvous roster equals the barrier agents of every call's team, in the same order; each PE's calls share one host history and one stream, at increasing `callAt`; `.ownRank` reach; every arrive of a barrier agent in the history is on the host counter, at most one before its first departure and at most one between its (j−1)-th and j-th departure, and none after the departure of its last call in the sequence; and distinct dynamic submissions that issue transfers have distinct `Action`s (occurrence numbers distinct across calls), because `Call.covered` counts one `Action` once. Then the only rendezvous edges that start at a member are its plans' arrives on the host counter, each guarded by (dⱼ) for its call. With one call at phase 1, on the history of a run from the launch's initial configuration, `Call.RunAdmittedSeq` is `Call.RunAdmitted` together with distinct `Action`s (`Call.singleton_iff`); on an arbitrary occurrence list only the direction from `Call.RunAdmittedSeq` holds: a forged delivery can bump a barrier counter. The admission is `Call.RunAdmitted`: `Call.TeamAdmitted`, (d), the host counter's rendezvous roster equal to the team's barrier agents, at most one arrive per barrier agent in the history over every phase or rendezvous counter, not only the host counter, and `.ownRank` reach. Then the only rendezvous edge that starts at a member is its plan's arrive on the host counter, which (d) guards. It is stated, not derived: no theorem in the lowering assumes it. A result that claims a happens-before order through a §5.9 plan must assume or prove it on its launch; a result that only computes or runs the plan need not. The §5.9 sign package lists each cited result. The owner's rule that copy-engine writes are not admitted without a named assumption (2026-12-06) is enforced by (d) only for the route through the rendezvous; see Non-claims for the delivery-wait route. |
| Event interface | A proxy CTA per rank, as A12's copy-engine proxy, runs the barrier. For each issuing agent a of each team PE k with c_a > 0 unsignalled transfers in k's covered prefix, it waits on `.delivered a` with `.ge c_a` in mode `.shmem .acquire`. It then runs the M2 rendezvous on `.rendezvous (2·key+1)`. The host key lies outside the invocation's device team keys; `HostBarrier.counter_disjoint` shows that it then meets no device barrier counter. Only existing `.wait` and `.bump` events on existing counters are used. The j-th call of a proxy is `Call.plan` with round `⟨key, j⟩`: its rendezvous arrive and departure wait run on the same counter `.rendezvous (2·key+1)` as every other call with that key, and its departure waits for j times the team size, where j counts the agent's arrivals on that counter up to and including this call; `RosterDiscipline` requires exactly this phase. Its delivery waits stay on `.delivered a`. Each delivery wait counts the issuing agent's unsignalled transfers in the distinct actions covered by the call's prefix from the start of the history, so its count is cumulative over calls. `Call.covered` counts one `Action` once, so the translation must give every dynamic submission that issues transfers its own `Action` (occurrence number), across calls. |
| Non-claims | Signalling puts. Streams that are not joined in. Termination; matched participation is precondition (b), not derived. MPG runs. Visibility at a third PE on a mixed fabric. That every unsignalled transfer of a counted agent lies either in the covered prefix or after its PE's barrier: the kernel translation supplies the per-launch issuers and counts. That the proxy CTA differs from every other agent of the launch, for example K13's CTAs: as A12 fixes distinct PIDs, this is the caller's obligation; admission excludes only the covered issuers. The plan's guarantees assume `Call.TeamAdmitted`: d is in the team, each PE appears once, and every member is admitted. That the list holds a call for every PE of the team is precondition (b), supplied by the caller. Precondition (d) is a predicate on the run's history; it is not derived from the launch, and the §5.9 sign package records which cited results assume or prove it. T03's initialization history, whose proxy writes its fill segment before the arrive, does not meet it; T03 claims no happens-before order through the plan. Not closed by (d): the signed counting edge into a plan's `.delivered a` wait orders every happens-before predecessor of any write to that counter, not only the counted transfers' payloads. Such a write is a delivered transfer's completion or a program's own bump of `.delivered a`, an add or a set. One route is a copy-engine write before a B3(b) mark that an issuing K12 agent acquires, followed by that agent's unsignalled put; it reaches the peer without the rendezvous. The delivery wait orders only the payload of the counted transfer; other HB predecessors that reach the peer through it need a named assumption. This is stated, not enforced: `Call.RunAdmitted` does not exclude the route, and the model's happens-before still has it (`delivery_wait_orders_copy` in the prefix test: a `Call.RunAdmitted` run, and the same order with no rendezvous roster). A Lean guard in the admission (list cu addendum, option (ii)) needs a classifier of copy actions, which the host submission history does not carry today. The owner chose option (v) on 2026-12-06 and amended it on 2026-12-07: the route stays a non-claim, the §5.9 sign package states for each cited result that it does not use the route, and a guard is to be built when the first cited result models a copy as an event that happens before a counted issuer. Ordering of earlier stream work's reads before a peer's later write (reuse of a buffer after the barrier): (d) removes the B3(b) route into the barrier agent, so such an order needs its own named assumption. For tutorial 08 these orders are A17 (`t08_reset_before_peer_write`: the owner's reset and K21 stores before the successor's next-call SET and copies, single-node ring) and A18 (`t08_read_before_peer_write`: the owner's buffer reads before a peer's next-call copies, ring and full mesh, one node). A result that claims a repeated-call order through these cells cites them; the plans of §5.9 do not supply it. Closed by admission ([#1181](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1181)): under `.global` reach the model's rendezvous edge also orders cells of a PE that is neither party of the pair (`global_orders_third_pe` in the prefix test), which precondition (c) does not allow. `Call.RunAdmitted` therefore requires `.ownRank` reach, under which `Call.Admitted.pairs_only_own_rank` holds. A call sequence whose barrier agents arrive more than once between two departures, after their last call's departure, or on another counter, is not admitted. The matching of every PE's j-th call is precondition (b), applied to each call, and is not derived. A delivery wait does not count a transfer whose `Action` repeats an earlier one. For repeated calls, that every unsignalled transfer of a counted agent lies in the j-th call's covered prefix or after its PE's j-th barrier is the translation's obligation, for each j. |
| Basis | E-NV29 (NV-USE): the documentation's own example orders a device-side put with an on-stream barrier on the same stream and reads the target's value afterwards, "to ensure that all updates have completed". E-NV13 (C API): the team barrier "ensures that all previously issued stores and remote memory updates, including AMOs and RMA operations, done by any of the PEs in the active set are complete before returning". The NVSHMEM implementation as read, at tag `v3.6.5-0` ([barrier kernel, `nvshmemi_h_to_d_coll_defs.cuh` L47–67](https://github.com/NVIDIA/nvshmem/blob/v3.6.5-0/src/include/internal/non_abi/nvshmemi_h_to_d_coll_defs.cuh#L47-L67); [`nvshmemxi_barrier_all_on_stream`, `barrier_on_stream.cpp` L64–72](https://github.com/NVIDIA/nvshmem/blob/v3.6.5-0/src/host/coll/barrier/barrier_on_stream.cpp#L64-L72)) and at `devel` commit `3b02f36a06296752a47affa1d0bc976d6b68dfac` ([`barrier.cu` L13–40](https://github.com/NVIDIA/nvshmem/blob/3b02f36a06296752a47affa1d0bc976d6b68dfac/src/host/stream/coll/barrier/barrier.cu#L13-L40)), read 2026-12-03. The kernel runs a quiet of the PE's transfers to every PE over every queue pair (`nvshmemi_transfer_quiet` with `NVSHMEMX_PE_ANY` and `NVSHMEMX_QP_ALL`) only when the job connectivity is `>= NVSHMEMI_JOB_GPU_LDST_REMOTE_ATOMICS`. It always runs the team sync. It runs `nvshmemi_transfer_enforce_consistency_at_target` only when the connectivity is `> NVSHMEMI_JOB_GPU_PROXY`, that is `NVSHMEMI_JOB_GPU_PROXY_CST`. Outside limited-MPG runs the all-PE form calls the team form over `NVSHMEM_TEAM_WORLD`. The implementation corroborates; it is not documentation. The Python on-stream documentation ([`nvshmem.core.collective.barrier`, NVSHMEM4Py 3.6.5](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/api/language_bindings/python/collectives.html), read 2026-12-08, #1274 survey N10) states no memory guarantee and adds nothing. E-NV29 shows one call. Repeated calls rest on the per-call text of E-NV13 and the barrier's "control returns only after all PEs called" sentence, applied to each call (I). |
| Basis, NVLink direct load/store path | As read, connectivity `NVSHMEMI_JOB_GPU_LDST_ATOMICS` or `NVSHMEMI_JOB_GPU_LDST` (direct load/store, for example NVLink only) is below `NVSHMEMI_JOB_GPU_LDST_REMOTE_ATOMICS`, so the kernel skips the quiet, and it also skips the consistency step. A put is then the issuing kernel's own stores, and its completion rests on the kernel boundary: the barrier kernel starts only after the kernels stream-ordered before it have ended (I). E-NV13 states global visibility on systems with only NVLink. Not claimed: E-NV29 does not state its fabric. The owner decided on 2026-12-04 (list bh, option (ii)) that the rule makes no claim for runs whose connectivity is `NVSHMEMI_JOB_GPU_LDST` or `NVSHMEMI_JOB_GPU_LDST_ATOMICS`. |
| Former open point | The 3.6.5 barrier Notes say that ordering APIs "issued on the CPU and the GPU only order communication operations that were issued from the CPU and the GPU, respectively". The owner settled this on 2026-12-03 with E-NV29: the documented example orders a put issued by a kernel with the on-stream barrier. |
| Treatment | documented: supported by a documentation example (E-NV29) and the implementation (decision of 2026-12-03) |

### 5.10 Base TileLang, synchronization

**Signed by the owner on 2026-12-12** (owner list 9, item 1; #1362, A3.7 step 2 of #89;
owner decision of 2026-12-09, Q1 (a) and Q2 (a); owner decisions of 2026-12-10 on the
sign package, 1 (a) to 5 (a) with 4 (b), and on #1298, Q1 (b)). The six rows joined by LF
have SHA-256 `92661fa644a1dce1ce0c61717efad43441f9b6b83418d18d6b78d7678c8f040c`. The rows read the calls that
`Statement.syncOp` (`VeriTile/TileLang/DSL/Sync.lean`) parses, except the
named barriers `named_barrier_arrive` and `sync_threads` with both operands,
which stay refused until a kernel in scope calls them and the owner signs a
reading. Their Lean instance table is
`VeriTile/Dist/Event/TileLangSync.lean`, separate from the table of
sections 5.1 to 5.8; sections 2 and 8 count these rows separately. Every row is at TileLang `35850c06` and cites TileLang documentation
(TL-INSTR) and docstrings at the pinned commit and, through D8, the CUDA
Programming Guide (E-CU7, for `sync_threads`); no row cites PTX.

| Primitive | Pattern | Evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- |
| `mbarrier_arrive` | b | E-TL1 (docstring at the pinned commit), E-TL7 | TL-BUILTIN, TL-INSTR | named assumption (A19) | One arrival of the calling thread, a release at CTA scope. The form with `cta_id` is not read |
| `mbarrier_expect_tx` | b | E-TL2 (docstring at the pinned commit), E-TL7 | TL-BUILTIN, TL-INSTR | named assumption (A19) | No event; the count is part of the weight of every phase |
| `mbarrier_wait_parity` | b | E-TL3 (docstring at the pinned commit), E-TL7 | TL-BUILTIN, TL-INSTR | named assumption (A19) | The parity names the phase that the caller has reached; an acquire at CTA scope. The parity operand stays a source expression until the caller evaluates it; an operand other than 0 or 1 has no reading |
| `tma_copy` | c | E-TL4 (docstring at the pinned commit) | TL-COPY | named assumption (A19) | Row for the load with `barrier=`. One transfer per call of the role, completed by adding its byte count to the mbarrier. A store, `cluster_mask` and the TileScale `src_pe`/`dst_pe` of 5.5 are not read here |
| `sync_threads` | b | E-TL5, E-TL6 (docstring at the pinned commit), E-CU7 | TL-INSTR, TL-BUILTIN, CU-PG | documented | Without operands: D8, the guide names `__syncthreads()`; the phase object is `blockPhaseId named W` with W the warp count of the launch (Q1 (a)). With both operands: no reading, the call is refused |
| `ws` | none | E-TL8 (docstring at the pinned commit) | TL-WS | documented | `T.ws(0)` and `T.ws(1)` select the threads with `tx` below 128 and with `tx` from 128 to 255, as the docstring writes it, for a one-dimensional block (root 9 has `threads=256`). Other roles, `-1`, several operands and blocks of more than one dimension are not read |

## 6. Inferences and decisions that apply to many rows

**Rules for the weakest reasonable semantics.**

| Rule | Applies to | Semantics |
| --- | --- | --- |
| W1 | An undocumented load, store or copy | A plain, unordered, non-atomic access to each element. A scope or semantic argument gives no ordering |
| W2 | An undocumented update, signal or fence | An update is a plain, non-atomic read-modify-write. A fence orders nothing and creates no synchronization edge |
| W3 | An undocumented value or query | No memory event. The result is an unspecified value of the result type |
| W4 | An undocumented function written in front-end source (`@triton.jit`, or a class of such methods) | The semantics of its body, each callee by its own row. The function adds no guarantee |
| W5 | An undocumented transfer | An initiation event with no completion event. From the initiation on the destination holds unspecified data, and no documented operation completes the transfer. A signal that belongs to it is not guaranteed to be written |
| W6 | An aspect that the documentation of a primitive omits | The row names the aspect. The omitted guarantee does not hold; the documented rest does |

**Inferences.**

- I1. Under W1 and W2 a conflicting concurrent access from another thread is a
  data race (E-CU2), which the semantic architecture treats as a failed
  execution. An undocumented helper is therefore usable only on data that no
  other agent touches concurrently.
- I2. `dl.wait` and the TileScale waits are not NVSHMEM routines. E-NV21 and
  E-NV1 then give the reading side nothing: after an NVSHMEM `fence` or `quiet`
  on the writing side, a reader that polls with `dl.wait` has no NVSHMEM
  guarantee. Its guarantee can come only from the CUDA C++ model: through D5
  for `dl.wait`, through A1 for the TileScale waits. This is the finding of
  ticket #11.
- I3. A wait at `gpu` scope creates no synchronization edge with a writer on
  another rank, because the device scope relates only threads of one device
  (E-CU1, E-CU3, E-TD1). This is the standing decision of ticket #24.
- I4. For `dl.wait` the comparison is not stated (W6). The proof may use only
  what both readings give: after the return, each signal was read with a value
  at least `waitValue`; the wait is guaranteed to return only if each signal
  holds exactly `waitValue` from some point until the wait reads it. The user
  adopted this reading on 2026-11-12 (D6).
- I5. Direct reading of the frozen manual replaces the prior indirect
  release-note inference. Section 4.2's comparison establishes the 3.6.5
  passages, including the different quiet visibility wording (E-NV2).
  E-NV22/23/24 are absent and remain unusable. A later implementation fix
  (E-NV25) is not proof that the earlier manual lacked E-NV11's contract.
- I6. Under W2 the store of `common_ops.set_signal` is plain. The kernel of
  tutorial 07 reads the same words with `dl.wait` (E-TD17). By I1 that pair is
  a data race. Tutorial 07 as written is therefore not provable under this
  table (section 10, item 2).

**Decisions.**

- D1. `fence` does not order non-blocking operations. The sources disagree
  (E-NV3); the weaker reading is taken, as ticket #11 decided.
- D2. Barrier and quiet visibility is taken as global only on a system with
  NVLink alone (E-NV15); otherwise it covers only the local PE's objects.
  Whether the two-GPU node of the project is such a system was not checked
  here. The release notes state a limit without that exception (E-NV26);
  whether D2 is weakened is open (section 10, item 4).
- D3. Where E-TD10 contradicts E-TD1, the definition E-TD1 governs. The example
  and best practice 5 of TD-SEM are not guarantees. The user confirmed this on
  2026-11-12; the contradiction is not reported upstream.
- D4. A `_block` or `_warp` routine is one event of the whole block or warp. A
  kernel in which not every thread calls it with the same arguments is
  rejected (E-NV16).
- D5. Documented reading of scope and order (user's decision of 2026-11-12).
  In kernel code of Triton-distributed the scope strings `gpu` and `sys`
  denote `cuda::thread_scope_device` and `cuda::thread_scope_system`, and the
  semantic strings `acquire` and `release` denote the memory order of the same
  name. A Triton-distributed primitive that takes these strings performs, for
  each element, an atomic operation of the CUDA C++ memory model at that scope
  and order: `ld` and `ld_vector` a load; `st` and `st_vector` a store;
  `atomic_add` and `atomic_cas` an atomic update; `wait` a sequence of loads
  that ends with a load satisfying its condition (D6). The reading formalises
  the prose definitions of E-TD1 with E-CU1, E-CU3 and E-CU4. It is part of
  the semantics, not a registered assumption, and a row that rests on it is
  `documented`. It covers these four strings only; everything else is in A1.
- D6. The comparison of `dl.wait` is the intersection of both readings, I4
  (user's decision of 2026-11-12).
- D7. NVSHMEM items that a proof does not rely on (rule of section 1; user's
  decision of 2026-11-12).

  | Item | Evidence | Dated by | Status | Rows that say so |
  | --- | --- | --- | --- | --- |
  | Flush routines | E-NV23 | Release notes: added in 3.7.0 (E-NV25); absent from the 3.6.5 ordering page | After 3.6.5: not relied on | `quiet`. No row binds a flush routine |
  | Counted signals | E-NV24 | Release notes: added in 3.8.0 (E-NV25); absent from the 3.6.5 signal page | After 3.6.5: not relied on | `signal_op`, `signal_wait_until`. No row binds a counted-signal routine |
  | GPU-thread notes on `fence` and `quiet` | E-NV22 | Direct archive comparison: absent from the 3.6.5 ordering page | Not part of the version of record: not relied on | `fence`, `quiet` |

  E-NV22 states the cross-thread claim that one elected GPU thread’s
  fence/quiet can order/complete earlier operations issued by other block threads
  after synchronization. No row rested on it, and the claim is not used for 3.6.5.

  Consequence of the third line: a `fence` or a `quiet` is taken to cover the
  operations that the calling thread issued. That a `fence` after
  `__syncthreads` also covers the stores of the other threads of the block,
  the pattern of tutorial 01 (E-TD11), is not assumed. The one registered
  exception is A21 (section 7): at the last arriver of the fixed D4 ring
  consumer, a `fence` is assumed to cover the earlier P2P stores of the other
  CTAs of the launch, carried to the calling thread by the `acq_rel` counter chain.

- D8. Documented reading of the block barrier (user's decision of
  2026-11-21, which admits the CUDA Programming Guide as a source). In kernel
  code of Triton-distributed, `language_extra.__syncthreads` denotes the CUDA
  C++ intrinsic `__syncthreads()`. Its memory order is what E-CU7 states: the
  call of each participating thread strongly happens before any participating
  thread is unblocked from the wait. It follows that every access that a
  participating thread performs before its call happens before every access
  that a participating thread performs after it is unblocked. Like D5 the
  reading is part of the semantics, not a registered assumption, and the row
  `__syncthreads` of section 5.4 is `documented` for it. The decision lets
  the same reading cover `T.sync_threads()` without arguments where its
  documentation ties it to `__syncthreads`. At `71e7145` it does: TS-INSTR
  lists the call as "Block-wide barrier (`__syncthreads()`)" (E-TS15). At
  `9ba8a605` no text names the intrinsic, so the call of the port stays under
  A5. D8 does not cover `T.sync_threads(id, count)`, for which TS-INSTR names
  the same intrinsic and A4 decides otherwise, nor `T.sync_warp` (A5). Calls
  in the target sets: K1 `T01:106` (before the `fence` and the `dl.notify` of
  `T01:107–116`) and `T01:137` (before `T01:138–146`); K3 `T03:78`; K4
  `T03:155` and `T03:167` (before the `putmem_signal_block` of
  `T03:169–177`); K11 `CO:168`; K16 `CO:180`, twice in K15. Reached by no
  tutorial of the set: `CO:65`, `CO:85`, `CO:114`, `CO:134`, `RS:315`,
  `RS:324`, `RS:336`, `RS:423`, `RS:430`.

- D9. Documented reading of the signal wait (owner's decision of 2026-12-14,
  owner list 23, item 17). In kernel code of Triton-distributed,
  `libshmem_device.signal_wait_until` denotes `nvshmem_signal_wait_until`
  (section 5.3), and `nvshmem_signal_wait_until` is a "wait or test call" of
  the 3.6.5 Data Consistency passage (E-NV32 (a); L-NV5 of LitmusTable.md):
  when a return of the wait is followed by a read operation of the same PE and
  both target local symmetric memory, the two accesses occur in order. The
  passage names no routine. The manual describes `nvshmem_signal_wait_until`
  in its Point-To-Point Synchronization section, whose routines "can be used
  to portably ensure that memory access operations observe remote updates in
  the order enforced by the initiator PE" (E-NV32 (b)). That the routine is
  such a wait call is this decision, not a sentence of the manual. With E-NV11
  it follows that a read of local symmetric memory that follows a return of
  the wait, where the wait read the value of a signal update, sees every data
  update that the writer side delivered before that signal update. Updates
  of the signal word by `nvshmemx_signal_op` (E-NV10), `set` or `add`, are
  also read as signal updates; E-NV11 names only the routines of Section
  NVSHMEM_PUT_SIGNAL and Section NVSHMEM_PUT_SIGNAL_NBI, so this too is
  this decision, not a sentence of the manual. For an `add`, D9 orders only
  the data delivered before the add whose result the wait read; that a
  `ge`, `eq` or `gt` wait also follows the earlier adds since the word's
  last non-add write is the counting edge of the model (`CountingEdge`;
  section 9, decisions of 2026-12-01, item 2), not D9. The writer side is
  not part of D9; at the sites that use D9 it is E-NV8 for a blocking
  put-with-signal (`putmem_signal_block`: K3 `T03:85`, K4 `T03:169`,
  `put_segment_signal` of the fixed tutorial 07 file, line 99), E-NV9 with the
  section 5.3 row "The signal completes its own payload only" for a
  non-blocking put-with-signal (`putmem_signal_nbi_block`: K4 `T03:139`), and
  `quiet` (E-NV2, L-NV6; LIT-c06) for a put completed by `quiet` before
  `signal_op` (the repaired K6 of tutorial 04). In the model the wait is
  lowered to `.wait (.word w) cmp v (.shmem .acquire)` (the `.signalWait` case
  of `Shmem.lean`), paired with the writer's `.shmem .release` signal. D9 adds
  one edge only: the delivered data is ordered before the wait's return. The
  orders that carry it on to the events after the return (later accesses, the
  end of the kernel) are all already signed: program order, the block barrier
  (D8), the kernel end and the stream order (B3(b)). Like D5 and D8 the
  reading is part of the semantics, not a registered assumption, and the row
  `signal_wait_until` of section 5.3 stays `documented` for it. D9 does not
  cover `dl.wait` and the TileScale waits (I2), the CUDA stream wait
  `_wait_eq_cuda` of tutorial 08 (`cuStreamWaitValue64`), counted signals
  (D7), or the implementation (section 10, item 3). At the D4 ring consumer,
  A22 states the same order for one site and stays an explicit premise of the
  D4 theorems; the signed D4 row of TargetLedger.md keeps its wording that the
  reader side is "unknown on NVSHMEM 3.6.5", with A22 as its explicit premise.
  Signed rows that use D9 when it was decided (census of #1583):
  `k3_implementsAll`, `k4_implementsAll`, `k4_completes`,
  `hostReturn_dispatch_correct`, `hostReturn_combine_correct`,
  `t07_implementsAll` and `t07_completes`.

**Claim boundary (DL-21, [#274](https://github.com/VeriInfra-Lab/VeriTile-2/issues/274)):** The `undocumented reliance` findings on K6 and D3 after non-blocking puts followed by `fence` (classified as documentation-level reliance, not confirmed hardware bugs) hold under this weaker reading D1 of the conflicting NVSHMEM 3.6.5 documentation, and do not assert that current NVSHMEM implementations or hardware misorder those puts.

**Claim boundary (DL-20):** Theorems relying on D9 (K3, K4, K6, K17, K18, and D3 models; A22 for the D4 ring and A23 for the D3 R rows are separate explicit premises) prove post-wait payload visibility only under this owner semantic reading of `signal_wait_until` rather than an explicit NVSHMEM 3.6.5 guarantee, and because D9 is a semantic decision rather than a named assumption, `#print_trust_assumptions` does not print it.

**How the readings registered on 2026-11-13 meet the rules above.** A3 to A8
are in section 7. The items below are inferences from the entries and from
lines read at the pins (file IDs as in section 7). The points they raised
were open in the first form of this block; the user decided each on
2026-11-21 (section 9), and each item now ends with that decision.

- I7. The block barrier and D7. D8 orders the stores of every thread of a
  block ahead of what any thread of the block does after `__syncthreads`, so
  ahead of the `fence` and the `dl.notify` of tutorial 01 (`T01:106–116`).
  The 3.6.5 manual makes the cover of another thread's stores by a fence
  depend on their being "made visible to the calling thread according to the
  rules of the memory model associated with the threading environment"
  (E-NV28). Decision of 2026-11-21: D7 stays as written. An NVSHMEM `fence`
  or `quiet` covers the operations of the calling thread, also after a block
  barrier. Tutorial 01 does not turn on it: its consumer waits with
  `dl.wait`, which is no NVSHMEM routine, so the fence gives the consumer
  nothing either way (I2). What the barrier gives tutorial 01 is the order
  from each thread's store to the notify of the one thread (LIT-b03). Whether
  a chain through that edge, which has block scope, reaches a consumer on
  another rank is the scope check of ticket S5.2
  ([`SyncEdge.covers`](../../VeriTile/Dist/Event/Access.lean)). The two waits of tutorial 01 are at scope `gpu` on words
  that a thread of another rank writes (`T01:88–96`, `T01:126–133`); I3 still
  gives them no edge (LIT-b02).
- I8. A4 and A5. A4 gives `T.sync_threads(id, count)` a rendezvous and no
  order. As first decided, A5 ordered memory through the barrier of the whole
  block only, and `T.sync_warp` had no entry; the dispatch and combine
  kernels of the DeepEP port use only the group form and `T.sync_warp` where
  an order is needed, so the form of LIT-a08 stayed undefined in K25, K26 and
  K28. Decision of 2026-11-21: A5 also orders the accesses of the threads
  that take part in a group barrier and in a `T.sync_warp` (clauses (b) and
  (c)). With it the copies of a group are ordered ahead of the release store
  of its tail (`DD:410`, `DD:652`, `DC:216`), the load of the tail by one
  thread ahead of the copies by the other threads of the group (`DD:461`,
  `DD:703`), and the wait of an elected lane ahead of the copies of its warp
  (`DD:334–339`, `DD:603–608`, `DC:175–180`). The order holds among the
  participants of one barrier only: A5 gives none between threads of two
  groups or two warps of a block.
- I9. A6, A7 and the port's offset handshake. The four volatile loads
  at `DD:432, 434, 674, 676` omit the scope (E-TS16). Under A7 the
  default `gpu` gives a relaxed load that does not cover a sender on
  another GPU. The sender's system-relaxed stores at `DD:314, 316, 584,
  586` have no release for the A6 acquire reading of the preceding
  `T.wait_ne` to pair with. The resulting E-CU2 conflict is conditional
  on the source model. LIT-b12 retains its W1 and A7 readings.
  At the pinned port `9ba8a605`, `ldst.h:195–198` selects the same
  `ld.volatile.global` instruction for `gpu` and `sys`. The `T.wait_ne`
  loop also uses a volatile load (`sync.cc:134`, `sync.h:59–63, 197–204`).
  PTX ISA 9.5 §8.4.2 gives both system-scope relaxed semantics with
  extra implementation constraints. Neither supplies an acquire.
  The offsets travel in the words themselves. A separate tail
  release/acquire pair publishes the queue payload. Same-proxy and
  platform conditions remain outside this check. Owner list 40 item 7
  withdraws F22 from counts and reporting. See [ML2](ModelLimitations.md#ml2-volatile-offset-loads-in-k25-and-k26)
  and [#1798](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1798#issuecomment-7765171586).
- I10. A8 and D5, A1, A2. D5, A1 and A2 say which operation of the CUDA C++
  model a call is. When such an operation is atomic at the system scope is a
  condition of the same model (E-CU5), and A8 assumes it. No statement of D5,
  A1 or A2 changes. When a kernel theorem
  uses a system-scope operation of D5, A1, A2 or A6 on a
  word accessed by threads on two GPUs, either the theorem or
  the applicability text of its ledger row names A8.
  One kernel does not fit: `barrier_all_on_stream` launches the
  compare-and-swap barrier K11 when the host query `supports_p2p_native_atomic`
  (bound to `cudaDeviceGetP2PAttribute` with
  `cudaDevP2PAttrNativeAtomicSupported` for devices 0 and 1, `UT:534–547`)
  returns true, and the store-and-load barrier K15 otherwise (`CO:257–261`).
  D5 reads the `st` and `ld` of K15 with `sys` as atomic operations at system
  scope (`CO:177–178`), so a theorem about K15 names A8, while tutorial 06
  reaches K15 on exactly the platforms where that query reports the attribute
  as not 1. On such a platform a theorem about K15 says nothing. The clause
  quoted in E-CU5 is the only one of its list that names GPU memory; what the
  list calls mapped memory was not examined. Decision of 2026-11-21: K15 is
  kept as proved under A8 and is not claimed on a platform that selects it;
  the point is revisited when a run records the attribute (section 10, item
  7). Neither D5 nor A8 is weakened.
- I11. A3, the remaining spin forms, and NVSHMEM. A3 covers a loop with an
  empty body. The three spin forms of the DeepEP port have a body
  (`DD:452–458`, `DD:694–700`, `DC:285–287`), and so have the two grid-barrier
  callees (`CO:82–83`, `CO:131–132`); the number of events of those threads
  depends on the schedule. Decision of 2026-11-21: the spin forms of the port
  are not covered by A3 and are left to the per-agent continuation of the
  segment interface. A3 leaves I2 and E-NV21 as they are: the wait has the
  mode of its load, a CUDA atomic or a plain access, so a spin wait on a word
  that an NVSHMEM routine writes still conflicts with that write (E-NV12).
  For the compare-and-swap form the signed event interface has no event that
  blocks and writes in one step. Decision of 2026-11-21: the form is mapped
  to a `wait` and a `set` write that S2.6 and S4.1 fire as one step; no
  constructor is added.

## 7. Named assumptions

All entries except A25 are registered in `VeriTile/Dist/Assumptions.lean`,
including the translation-correctness entry N5′
(`documented_atomic_update_lowering`, #43 and #608). A25 is registered once by a
`trust_assumption` attribute in `bench/dist/K6FenceReading.lean`.
N5′ is narrowed by #82 (S3); see
"Atomic updates (N5′)" below. Import
`VeriTile.Dist.Meta.PrintTrustAssumptions` and run `#print_trust_assumptions T`
to see the names and classes of the registered assumptions reached from
the type and proof of theorem `T` through their Lean dependencies. An
unregistered declaration reached in `VeriTile.Dist.Assumption` is an error
unless it is a theorem, a matcher or sparse-cases auxiliary recorded by Lean,
or a definition with a Lean-reserved name. A reserved name alone does not
exempt opaque or inductive declarations. Every reached type and available
body is still inspected, including across imports.

Each entry has the fields of the registry of ticket S5.3 as the map states
them: name, statement, source or rationale, affected kernels. The class of
ticket S5.1 and the status are added. The freeze ticket S5.1 fixes the names.
For A1, A2, and A9, affected kernels across the vendored Triton-distributed targets (`bench/dist/`) are traced from host and kernel entry points by Python AST call-graph analysis (`scripts/check_registry_affected_kernels.py`); external un-vendored helpers and TileScale/DeepEP files are noted explicitly as outside the vendored AST set. Every §7 signed assumption Statement is pinned by SHA-256 in `scripts/check_registry_affected_kernels.py` (alongside `scripts/check_assumption_citers.py`, `scripts/check_stream_join_text.py`, and `scripts/check_a14_lane_source_text.py`). A3 to A8 say before A3 how theirs were found.

### A1 `undocumented_scope_order_vocabulary`

A1 is the remainder of the former `scope_order_vocabulary` after the user's
decision of 2026-11-12. The four strings that the Triton-distributed
documentation defines moved to D5 and are no longer assumed. The name of the
remainder was chosen in this revision.

| Field | Value |
| --- | --- |
| Name | `undocumented_scope_order_vocabulary` |
| Class | semantic source |
| Status | Kept as a registered named assumption, in this narrower form, by the user's decision of 2026-11-12. Clause (d) was added for the row of section 5.7 and confirmed by the user's decision of 2026-11-21: the `sem` and `scope` strings of base Triton's `tl.atomic_add` have the meaning of the strings of the same name in `language_extra` (section 9, "Decisions of 2026-11-21", item 1). Statement SHA-256 `cee804caa6cf3f7ff71e172d9c31a872e394cb1d62ff3f4430e379f2799e1e29` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | Where no document defines a string or a return value, the reading of D5 is assumed: the string denotes the CUDA C++ thread scope or memory order of the same name, and the primitive performs, for each element, an atomic operation of the CUDA C++ memory model at that scope and order. (a) In kernel code of Triton-distributed the scope string `cta` denotes `cuda::thread_scope_block`, and the semantic strings `relaxed` and `acq_rel` denote the memory order of the same name. (b) `language_extra.atomic_add` is a fetch-add that returns the previous value, and `language_extra.atomic_cas` is a strong compare-exchange that returns the value read. (c) In kernel code of TileScale the scope strings `gpu` and `sys` denote `cuda::thread_scope_device` and `cuda::thread_scope_system`, and the semantic strings `relaxed`, `acquire`, `release` and `acq_rel` denote the memory order of the same name; `T.ld` is a load, `T.st` a store, `T.atom_add` a fetch-add, and a wait a sequence of loads that ends with a load satisfying its condition. (d) For base Triton `tl.atomic_add` in kernel code of Triton-distributed the scope strings `cta`, `gpu` and `sys` denote `cuda::thread_scope_block`, `cuda::thread_scope_device` and `cuda::thread_scope_system`, and the semantic strings `relaxed`, `acquire`, `release` and `acq_rel` denote the memory order of the same name. Nothing is assumed for any other string (`weak`, `volatile`, `sc`, the empty string), nor for `cta` in TileScale |
| Source or rationale | (a) TD-SEM defines only `gpu`, `sys`, `acquire` and `release` (E-TD1, D5); TD-API takes a scope and a semantic without listing their values (E-TD8), and the CUDA definitions default to `relaxed` (E-TD16). (b) TD-API says "Atomic add operation" and "Atomic compare-and-swap" and describes no return value (E-TD8); the docstring says "the result of atomic_add" (E-TD14). (c) TS-API lists its strings and defines none; it does not list `cta` (E-TS13). The return value of `T.atom_add` is not assumed: its docstring states it (E-TS5). (d) The Triton documentation lists the strings with glosses and defines none; it does state atomicity and the return value, which are not assumed (E-TR1). For all clauses: the map names the CUDA C++ memory model as the source of semantics for scoped accesses (E-CU1, E-CU3, E-CU4) |
| Affected kernels | AST call-graph trace (vendored `bench/dist/`): clause (a) reached by D2 (`D2:all_to_all_v_2d_kernel_v2`, `D2:exchange_split_offset_2d_intra_node`, `D2:single_block_prefix_sum_kernel_scan_scan`); D3 (`D2:single_block_prefix_sum_kernel_scan_scan`, `D3:all_to_all_v_2d_inter_node_kernel`); clause (b) reached by T05 (`common_ops.barrier_all_intra_node_atomic_cas_block`); T06 (`common_ops.barrier_all_intra_node_atomic_cas_block`); D1 (`common_ops.barrier_all_intra_node_atomic_cas_block`); D2 (`D2:all_to_all_v_2d_kernel`, `D2:all_to_all_v_2d_kernel_v2`, `common_ops.barrier_all_intra_node_atomic_cas_block`); D3 (`D3:all_to_all_v_2d_inter_node_kernel`, `common_ops.barrier_all_intra_node_atomic_cas_block`); D4 (`D4:moe_gather_rs_grouped_gemm_kernel`, `D4:moe_gather_rs_grouped_gemm_persistent_kernel`, `D4:reduce_topk_reduce_scatter_a2a_intra_node_kernel`, `D4:reduce_topk_reduce_scatter_ring_intra_node_kernel`, `common_ops.barrier_all_intra_node_atomic_cas_block`, `moe_utils.calc_gather_scatter_index_v2_kernel`); D5 (`D5:moe_gather_ar_grouped_gemm_kernel`, `D5:moe_gather_ar_grouped_gemm_persistent_kernel`, `D5:reduce_topk_allreduce_kernel`); D6 (`D6:_copy_and_reset_and_barrier_all_kernel`); clause (d) reached by T08 (`T08:kernel_gemm_rs_producer_persistent`); D4 (`moe_utils.calc_gather_scatter_index_kernel`, `moe_utils.calc_gather_scatter_index_v2_kernel`); D5 (`moe_utils.calc_gather_scatter_index_kernel`); D6 (`D6:calc_sorted_gather_index_kernel`); no vendored A1 call reached from T01, T02, T03, T04, T07; unreached by T06/T08 in `reduce_scatter.py`: `reduce_scatter.reduce_scatter_ring_push_1d_intra_node_kernel`, `reduce_scatter.reduce_scatter_ring_push_1d_intra_node_rma_kernel`. Triton-distributed pinned-site and external un-vendored notes: clause (a) `kernels/nvidia/reduce_scatter.py` (`st` without a semantic in unreached `reduce_scatter_ring_push_1d_intra_node_kernel`) and external un-vendored `kernels/nvidia/allgather_gemm.py` (T07 imports only host `create_ag_gemm_context`, which launches no kernel from it). Clause (b): `kernels/nvidia/common_ops.py` (`atomic_cas` in K11 reached by T05, T06, and K-M barrier callers; `atomic_add` in external un-vendored grid-barrier callees reached via `barrier_on_this_grid` / `cooperative_barrier_on_this_grid`), `kernels/nvidia/reduce_scatter.py` (unreached by T06/T08) and external un-vendored `kernels/nvidia/gemm_reduce_scatter.py` (standalone library mirror, not imported by T01–T08 or K-M). Clause (d): tutorial 08 and external un-vendored `kernels/nvidia/gemm_reduce_scatter.py` (`tl.atomic_add` with `release` and `gpu`). No longer affected: `dl.wait(..., "gpu", "acquire")` of tutorials 01 and 07, and every `ld` or `st` with `gpu` or `sys` and `acquire` or `release` (D5). External un-vendored TileScale, clause (c): `examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py`, `example_allgather_gemm_specialized.py` and `gemm_allreduce/example_gemm_ar_specialized.py` (`T.wait_eq`, `T.wait_ge`); `gemm_reducescatter/example_gemm_rs_overlapped.py` (`T.st`, `T.atom_add`). The targets are the `_overlapped` variants (section 9, item 9). K-M extension (all links at the TD pin): clause (a), [D2 default-semantic ld/st](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py#L69-L93) and [L192–197](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py#L192-L197), [D3 default-semantic ld/st](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L212-L251) and [L295–297](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L295-L297); clause (b), [D4 atomic_add release/gpu](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py#L243-L245), [L324](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py#L324-L326) and [release/sys L723](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py#L723), [D5 release/gpu and release/sys](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_ar.py#L398-L400) and [L479–481](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_ar.py#L479-L481), plus [common atomic_cas sys/release and sys/acquire](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L168) reached by the K-M barrier callers. Clause (d), [D6 tl.atomic_add relaxed/gpu](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py#L124-L125) and [L160–161](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py#L160-L161), external un-vendored [threadblock_swizzle_ag_moe_kernel relaxed/gpu](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/threadblock_swizzle_ag_moe_triton.py#L183-L184) (launched by D6 `sort_topk_ids_align_block_size`) and vendored [moe_utils relaxed/gpu](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_utils.py#L209) / [L297](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_utils.py#L297) (reached by D4 and D5). The other scoped calls do not enlarge A1: [D3 gpu/acquire loads and gpu/release stores](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L264-L271) and [D4 release stores](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py#L243-L245) / [L324–326](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py#L324-L326), [D4 acquire waits](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py#L583) / [L667](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py#L667), [D5 release store and acquire load](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_ar.py#L617-L621) and [D5 acquire wait](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_ar.py#L591) keep D5; [D2 membar(sys)](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py#L410) and [D3 membar(gl/sys)](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L179-L274) keep W2, including the undocumented gl spelling. The [D3 ld_acquire(..., "sys") calls](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L236) and [L291](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L291) retain W1: their scope argument grants no acquire guarantee. [D6 dl.wait(..., "gpu", "acquire")](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py#L600) retains D5. The [common_ops atomic_add(scope="gpu", semantic="release")](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L76) and [L125](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L125) are reached via [barrier_on_this_grid](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L138-L142) and belong to clause (b); the wrapper adds no guarantee. The [common_ops ld_acquire(ptr, scope="gpu") calls](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L83) and [L132](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L132) of the same two callees retain W1: their scope argument grants no acquire guarantee. No assumption is added for these calls. |
| Affected D4 repaired variant (decision cs) | The [D4 repair](../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py) uses clause (a) for the `acq_rel` ordering and clause (b) for the returned old value of three `language_extra.atomic_add` calls. The two grouped-GEMM producers update a GPU-scoped local counter. The six-CTA ring updates a system-scoped local counter before its last CTA sends a separate NVSHMEM SET to a peer. |

For the string-to-PTX-qualifier vocabulary table covering the front ends and pinned `language_extra.py` (limits row DL-10, `#1796`, where the "nothing below PTX is cited" rule is relaxed for that item only), see [PtxQualifierVocabulary.md](PtxQualifierVocabulary.md).

**Claim boundary (DL-10, [#272](https://github.com/VeriInfra-Lab/VeriTile-2/issues/272)).** Theorems relying on A1 or N5′ (`documented_atomic_update_lowering`, including K11, K19, K21, and D4) prove correctness only under the assumed CUDA C++ meanings of the listed undocumented scope/order strings, atomic return values, and the trusted front-end atomic-update lowering table, not from front-end documentation guarantees or verified compiler/hardware lowering.

### A2 `notify_atomic_release`

| Field | Value |
| --- | --- |
| Name | `notify_atomic_release` |
| Class | semantic source |
| Status | Accepted by the user on 2026-11-12 as a registered named assumption. Statement SHA-256 `8fd2f6cd91c489e18dd60f1ae37f779c3df67a6893bf7a465d04eb66037b4874` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | `dl.notify(ptr, rank, signal, sig_op, comm_scope)` performs one atomic update of the 64-bit signal word at `ptr` on rank `rank`, with release ordering, by the calling thread: a store of `signal` for `sig_op="set"`, a fetch-add of `signal` for `sig_op="add"`. The scope is the system scope for `comm_scope="intra_node"` and the device scope for `comm_scope="gpu"`. Nothing is assumed for `comm_scope="inter_node"`, and nothing about stores issued by other threads |
| Source or rationale | The documentation says only "Send a signal to a remote rank" with `sig_op` `"set"` or `"add"` (E-TD2, E-TD3). It states no atomicity, scope or ordering, and it does not list the value `gpu`, which tutorial 08 passes. The examples of TD-SEM and TD-T01 pair `notify` with `wait(..., "acquire")` as the only synchronization between producer and consumer (E-TD10, E-TD11). Without the assumption `notify` falls under W2, and each `notify` races with the matching `wait` |
| Affected kernels | AST call-graph trace (vendored `bench/dist/`): reached by T01 (`T01:producer_consumer_kernel (intra_node)`); T08 (`T08:kernel_gemm_rs_producer_persistent (gpu)`); none reached from T02, T03, T04, T05, T06, T07, D1, D2, D3, D4, D5, D6. Triton-distributed: Tutorial 01 (two calls, `intra_node`); tutorial 08 (`comm_scope="gpu"`, own rank); external un-vendored `kernels/nvidia/gemm_reduce_scatter.py` is a standalone library mirror with the same call as tutorial 08, not imported by any target. |

**Claim boundary (DL-11, [#272](https://github.com/VeriInfra-Lab/VeriTile-2/issues/272)).** Theorems covering `dl.notify` (K1 and K19) prove synchronization only under the assumed single atomic release update at system or device scope (A2) and do not establish that `dl.notify` is documented or implemented with that atomicity, scope, ordering, or cross-thread store coverage.

**A3 to A8** are the six readings that the user decided on 2026-11-13 to
register (comment on ticket #37; section 9). They are decisions, not findings.
Each entry states what was decided and nothing more; what the decision leaves
out is said in the statement, and what follows when two entries meet is in
section 6 (I7 to I11). The names were chosen in this revision (ticket S2.7);
the freeze ticket S5.1 fixes them. A9, A10 and the present form of A5 come
from the user's decisions of 2026-11-21 and have the same form; A5 was renamed
then. On 2026-11-27 the user registered A11 for CTA-scoped accesses in the pinned DeepEP intranode port and A12 for the two rank-local stream handoffs in ordinary T05. Two fields are added: what goes beyond
documentation, in one sentence, and the constructor of the signed event
interface (`VeriTile/Dist/Event.lean`) that carries the reading;
ticket S2.6 fixes the map from primitives to events.

Affected kernels were found by reading the cited lines at the pins on
2026-11-17 (for A5, A9 and A10 on 2026-11-21, in new clones at the same
commits), for the two proof-target sets of
[EventControlFlow.md](EventControlFlow.md): tutorials 01 to 08 with the
helpers they reach, and the DeepEP version 1 port. K1 to K28 are the rows of
its section 4. Which tutorial reaches which helper is taken from its section 2
and was not traced again. Lines are cited as `ID:line`:

| ID | File |
| --- | --- |
| T01, T03, T05, T06, T08 | `TD:tutorials/01-distributed-notify-wait.py`, `03-inter-node-allgather.py`, `05-intra-node-reduce-scatter.py`, `06-inter-node-reduce-scatter.py`, `08-overlapping-gemm-reduce-scatter.py` |
| CO | `TD:python/triton_dist/kernels/nvidia/common_ops.py` |
| RS | `TD:python/triton_dist/kernels/nvidia/reduce_scatter.py` |
| UT | `TD:python/triton_dist/utils.py` |
| DD | `TS9:examples/distributed/deepseek_deepep/intranode/dispatch.py` |
| DC | `TS9:examples/distributed/deepseek_deepep/intranode/combine.py` |
| DL | `TS9:examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py` |

### A3 `spin_wait_one_blocking_event`

| Field | Value |
| --- | --- |
| Name | `spin_wait_one_blocking_event` |
| Class | semantic source |
| Status | Registered by the user's decision of 2026-11-13. Statement SHA-256 `1433c77ce98d17b03f54c3b5004e251bffe04216254f36f52b4957afb85d7dda` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | In kernel code, a loop with an empty body whose condition is one comparison of the value that one call returns, the call being a load of one word or an `atomic_cas` on one word, is one blocking event of the thread that runs it. (a) Load: `while ld(p, …) != v: pass` blocks until a load of the word at `p` returns a value for which the condition is false, and is that one load. (b) Compare-and-swap: `while atomic_cas(p, c, d, …) != c: pass` blocks until the word at `p` holds `c` and replaces it by `d` in the same step. The rounds that fail have no effect. The event has the mode that the row of the called primitive gives the call (D5, A1, or W1 for an undocumented helper): this entry adds no atomicity, scope or order. Not covered: a loop whose body does anything, also when the body only repeats the load; a condition that reads more than one word, combines the values of several threads or calls another primitive; a compare-and-swap whose result is compared with anything but its own compare value. Nothing is assumed about termination: that the event ever fires is the forward-progress assumption of ticket #20 |
| Source or rationale | Documentation: TD-API describes one call, `ld` as "Load with memory ordering" and `atomic_cas` as "Atomic compare-and-swap" (E-TD8). The message-passing example of the CUDA C++ memory model waits with `while(flag.load(memory_order_acquire) != 1);` (E-CU6). Not stated: that such a loop is one operation, how many loads it performs, or that a round of a compare-and-swap that fails does nothing but read (A1, clause (b), assumes the strong compare-exchange). Why the kernels need it: each failing round is one more atomic access, so the number of events of a thread depends on the schedule and no list of events is fixed before execution (`EventControlFlow.md`, section 1.2: K11, K15, K16). The litmus rows LIT-a03 and LIT-a06 state these loads and swaps as "repeated". With the entry each such thread has three events. Without it nothing is undefined behaviour; the kernels are outside what a fixed list of events expresses |
| Affected kernels | Triton-distributed, in the target sets: K11 `barrier_all_intra_node_atomic_cas_block`, `CO:162–163` (0 to 1 with `sys`, `release`, on a word of rank `thread_idx`) and `CO:166–167` (1 to 0 with `sys`, `acquire`, on a local word); K16 `_barrier_all_intra_node_non_atomic_once_block`, `CO:178–179` (`ld` with `sys`, `acquire`), which K15 runs twice (`CO:194`, `CO:196`). Tutorial 05 launches K11 (`T05:216`); tutorial 06 launches K11 or K15 through `barrier_all_on_stream` (`T06:344`, `CO:257–261`). Covered by the form but reached by no tutorial of the set: `RS:313–314`, `RS:322–323`, `RS:421–422`, `RS:428–429` (`ld` with `acquire`, empty body). Not covered, because the body repeats the load: the two grid-barrier callees, `CO:82–83` and `CO:131–132`. The eight tutorial files contain no `while` (text search). DeepEP version 1 port: none. Its three spin forms have a body: in `DD:452–458` and `DD:694–700` the `T.ld` is a statement of the body and the leaving branch stores to CTA-shared memory before `break`; in `DC:285–287` the body repeats the `T.ld` and the condition is the warp vote `T.warp_any`. Decision of 2026-11-21: these forms are not covered by A3 and are left to the per-agent continuation of the segment interface. Clause (a) also covers the empty spin on `topk_done` at D5:621–622 in `moe_reduce_ar.py` and the original D3 `ld_acquire` spins on `exchange_meta_signal` (D3:236) and `per_node_data_signal` (D3:289–292). The D5 `dl.wait` at D5:591 is outside A3. |
| Beyond documentation | That replacing the schedule-dependent rounds of such a loop by one blocking event loses no behaviour: the documentation describes each call and never the loop |
| Event interface | (a) `Event.wait (.word p) cmp n mode`, with `cmp` the comparison under which the loop leaves. (b) No single constructor: the signed interface has no event that blocks and writes. Decision of 2026-11-21: the form is mapped to `Event.wait (.word p) .eq c mode` and a `set` write of `d` to the same word (`Event.bump` with `set`), and the map of S2.6 and the step relation of S4.1 fire the two as one step. No constructor is added |

**row 29, reading CAS-split (user decision aa A2, 2026-11-30).**
The wait uses `acquire` for a source order of `acquire` or `acq_rel`,
and `relaxed` otherwise. The successful set uses `release` for a
source order of `release` or `acq_rel`, and `relaxed` otherwise.
Both halves retain the source scope and the pair fires in one step.
The K11 send uses a system-scope relaxed wait and release set.
The receive uses a system-scope acquire wait and relaxed set.
See [the decision on #698](https://github.com/VeriInfra-Lab/VeriTile-2/issues/698#issuecomment-7284605695).

**Claim boundary (DL-12, [#272](https://github.com/VeriInfra-Lab/VeriTile-2/issues/272)).** Theorems relying on A3 (K11, K15, K16, every row that calls K11, D5's `moe_reduce_ar.py:624` A3 (a) spin, and D3's two `ld_acquire` spins) prove behavior only when each eligible empty-body spin loop is abstracted as a single blocking event whose failed rounds have no effect, and do not prove loop termination, iteration bounds, or equivalence with hardware spin retries.

### A4 `sync_threads_group_barrier`

| Field | Value |
| --- | --- |
| Name | `sync_threads_group_barrier` |
| Class | semantic source |
| Status | Registered by the user's decision of 2026-11-13. Statement SHA-256 `58ca425186ff6fd0025cba7934ca26fad6d2cc2ac8aba7948800841d85825935` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | In kernel code of TileScale, `T.sync_threads(id, count)` with both arguments is a barrier of one thread block among the `count` threads of the block that call it with that `id`: the k-th such call of a thread returns only after each of these `count` threads has made its k-th call with that `id`. It is a rendezvous and nothing else. This entry assumes no order between memory accesses of different threads; A5, clause (b), adds one by the decision of 2026-11-21 (I8). Nothing is assumed when the number of threads of the block that call it with that `id` is not `count`, for two calls with one `id` and different counts, or for a call with one argument |
| Source or rationale | Documentation: the docstring at both commits is "Synchronize all threads in a block." for every form of the call, and the programming guide of `71e7145` lists "`T.sync_threads([barrier_id, arrive_count])`: Block-wide barrier (`__syncthreads()`)." (E-TS15). Not stated: what the two arguments do, and that the call with arguments waits for `count` threads and not for the block. Why the kernels need it: in K25, K26 and K28 the groups of one block run loops with different numbers of rounds, and the only barrier inside those loops is this call with the index and the thread count of the group (`EventControlFlow.md`, sections 1.3 and 8, item 1). Read as the documentation words it, as a barrier of all threads of the block, a group would wait for threads that are in another round or have left their loop (an inference; nothing was run). No litmus row has this form: LIT-a08 is written with the call without arguments |
| Affected kernels | DeepEP version 1 port only. K25 `dispatch_main`: `DD:410` (sender), `DD:461` and `DD:509` (receiver), arguments `responsible_rank, num_threads_per_rank`. K26 `cached_dispatch_main`: `DD:652`, `DD:703`, `DD:738`, the same arguments. K28 `combine_main`: `DC:216` (sender), arguments `send_rank_id, threads_per_rank`. That exactly `count` threads of the block pass each `id` was not checked. Triton-distributed has no such call. Outside the targets a text search finds the form in `TS:examples/gemm_sm100/gemm_tcgen5mma_ws_clc.py` and `TS:examples/deepseek_v32/topk_selector.py`; those files were not read |
| Beyond documentation | That the two arguments restrict the barrier to `count` threads, against the wording "all threads in a block" of the only documentation |
| Event interface | `Event.bump` and `Event.wait` on `Counter.phase c id`, with `id` the first argument. The entry gives no order; the mode that forms a `SyncEdge` between two threads of the group comes from A5, clause (b) |

### A5 `tilescale_barrier_orders_memory`

The name changed in this revision. It was `block_barrier_orders_memory`
while the entry was about `__syncthreads` and `T.sync_threads()`. The
decisions of 2026-11-21 moved `__syncthreads` to D8 and added the group and
warp barriers, so the entry now holds three TileScale barriers.

| Field | Value |
| --- | --- |
| Name | `tilescale_barrier_orders_memory` |
| Class | semantic source |
| Status | Registered by the user's decision of 2026-11-13 for the barrier of the whole block; extended to the group and warp barriers, and reduced by what D8 documents, by the user's decisions of 2026-11-21. Statement SHA-256 `95f947c3372feb8bc04743055449651904f135f3d900fedf9e38b8aae244f59f` (pinned by `scripts/check_registry_affected_kernels.py`). Affected kernels of clause (a) widened to K22, K24 and K27 by the owner's decision of 2026-12-24 (owner list 80 item 3 (a)); the Statement is unchanged. |
| Statement | In kernel code of TileScale, a barrier orders the memory accesses of the threads that take part in it: every access that a participating thread performs before it arrives at a phase of the barrier happens before every access that a participating thread performs after it returns from that phase. The order is the happens-before of the CUDA C++ memory model (E-CU2). Three barriers are covered. (a) `T.sync_threads()` without arguments where no documentation names `__syncthreads` for it, which is the case at `9ba8a605`; the participants are the threads of the block. Where the documentation does name it, at `71e7145`, the order is documented and not assumed (D8). (b) `T.sync_threads(id, count)`; the participants are the `count` threads of the group to which A4 gives the rendezvous. (c) `T.sync_warp()` without a mask; the participants are the threads of the warp. The rendezvous itself is not assumed here: for (a) and (c) it is what the docstrings state, for (b) it is A4. Nothing is assumed between threads of two groups or two warps, for `T.sync_warp` with a mask, for `barrier_on_this_grid` (A9), for a barrier between blocks or ranks (`T.sync_blocks`, `T.barrier_blocks` and the NVSHMEM barriers keep their rows), or for what an NVSHMEM `fence` or `quiet` after a barrier covers (D7; I7) |
| Source or rationale | Documentation: `sync_threads` has the docstring "Synchronize all threads in a block." at both commits (E-TS15), and `sync_warp` has "Synchronize all threads in a warp." (E-TS18). These state a synchronization. Not stated: any order between memory accesses of different threads across the barrier; for the form with arguments, not even who takes part (A4). The CUDA Programming Guide states such an order for the CUDA C++ intrinsics (E-CU7, E-CU8), and TS-INSTR names those intrinsics at `71e7145`; no text at `9ba8a605` does, and no intrinsic is named that waits for `count` threads. Why the kernels need it: without it nothing orders the copies of the other threads ahead of what one thread publishes after the barrier, and the peer's accesses race with those copies. That is LIT-a08 (a warp copies, the block synchronizes, another lane publishes), marked N, and its form with the group barrier in K25, K26 and K28 (I8) |
| Affected kernels | DeepEP version 1 port only. (a) K22 `get_dispatch_layout_main`, the two calls that the DL-85 insertion adds (`layout-explicit-barriers.patch`, patched lines 103 and 149 of `get_dispatch_layout.py`, directly before the reader guards `DL:103` and `DL:147`); K23 `notify_dispatch_main`, `DD:87` and `DD:114`, and in its repaired variant (`notify-barrier-acquire.patch`) the calls at patched lines 74 and 107 of `dispatch.py`; K24 `cached_notify_dispatch_main`, repaired variant only, patched line 221 of `dispatch.py` (`notify-barrier-acquire.patch`); K27 `cached_notify_combine_main`, repaired variant only, patched line 43 of `combine.py` (`notify-combine-barrier-acquire.patch`); K28 `combine_main`, `DC:237` (receiver). (b) K25 `dispatch_main`, `DD:410`, `DD:461`, `DD:509`; K26 `cached_dispatch_main`, `DD:652`, `DD:703`, `DD:738`; K28, `DC:216`. (c) K25, `DD:317` and `DD:339`; K26, `DD:587` and `DD:608`; K28, `DC:180`, `DC:289`, `DC:348`. At the pin these are all calls of `T.sync_threads` and `T.sync_warp` in the directory (text search); the calls of K22, K24 and K27 and the patched-line calls of K23 exist only in the project's patched variants. No kernel of Triton-distributed: its `__syncthreads` is read by D8 |
| Beyond documentation | That these three TileScale barriers are points of memory ordering among their participants: the text at `9ba8a605` states a synchronization and no order, and for the group form not even the participants |
| Event interface | `Event.bump` and `Event.wait` on `Counter.phase c id`, in a mode that pairs between any two participants: an `atomic` mode at scope `cta` with a release side on the arrival and an acquire side on the return, so that `SyncEdge` holds from every arrival to every return of a phase. The header of `VeriTile/Dist/Event.lean` describes the barrier as "a counter written and waited on at scope `cta`". No kind of `Counter` names a warp; which `phase` a warp barrier is, S2.6 fixes |

### A6 `deepep_v1_wait_scope_order`

| Field | Value |
| --- | --- |
| Name | `deepep_v1_wait_scope_order` |
| Class | semantic source |
| Status | Registered by the user's decision of 2026-11-13. Statement SHA-256 `5e1812bd636731d0b00d67dc3e564c3c1cd06625d295eedab690c45f4ba26f85` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | In kernel code of the DeepEP version 1 port (TileScale at `9ba8a605`, directory `examples/distributed/deepseek_deepep/intranode/`) and nowhere else, a call `T.wait_ge(value, expected, peer)` or `T.wait_ne(value, expected, peer)` has the scope `sys` and the semantics `acquire`, which are the defaults that TS-API gives the waits of the same names at `71e7145` (E-TS6). What a wait with these two strings is, is A1, clause (c); it is not assumed a second time here. Nothing is assumed for the other four waits at `9ba8a605`, for any other name whose parameters differ between the two commits, for what `peer` denotes at `9ba8a605` (A10 states that), or for TileScale at `9ba8a605` outside that directory |
| Source or rationale | Documentation, at `71e7145`: "`T.wait_ne(value, expected, peer=-1, scope="sys", semantics="acquire")`", "`T.wait_ge(value, expected, peer=-1, scope="sys", semantics="acquire")`" and "Valid wait scopes are `sys` and `gpu`; valid semantics are `acquire` and `volatile`. A non-negative `peer` remaps the polled address to that peer." (TS-API, E-TS6). At `9ba8a605` the two functions take `(value, expected, peer=-1)`, their docstrings are "Wait until value != expected" and "Wait until value >= expected", and the reference page does not exist (E-TS16). Not stated: any scope or order for the waits of `9ba8a605`, and that the page of `71e7145` describes them; `71e7145` is on another branch and is neither an ancestor nor a descendant of `9ba8a605` (`DeepEPInventory.md`, section 4.2). Why the kernels need it: without a scope and an order the waits are polls by plain loads (W6, W1) of words that a peer stores, a data race by I1, in every sender round and at every receiver start of K25, K26 and K28. The litmus rows LIT-a07, LIT-a08 and LIT-b12 are stated for the interface of `71e7145` for this reason (LIT-b12, field "Mark") |
| Affected kernels | K25 `dispatch_main`: `T.wait_ge` on the head word of the peer, `DD:334–338` (sender); `T.wait_ne` on the two local offset words, `DD:431` and `DD:433` (receiver). K26 `cached_dispatch_main`: `DD:603–607`; `DD:673` and `DD:675`. K28 `combine_main`: `T.wait_ge`, `DC:175–179` (sender, `peer=send_rank_id`). These are all calls of `T.wait_` in the directory (text search). No kernel outside the port |
| Beyond documentation | That the reference page of another commit, on another branch, describes the two waits of `9ba8a605`, whose own text states neither scope nor order |
| Event interface | `Event.wait (.word p) .ge n (.atomic .sys .acquire)`, and the same with `.ne`. The mode rests on A1, clause (c), and, for a word that threads of two GPUs access, on A8 |

### A7 `deepep_v1_volatile_load_relaxed`

| Field | Value |
| --- | --- |
| Name | `deepep_v1_volatile_load_relaxed` |
| Class | semantic source |
| Status | Registered by the user's decision of 2026-11-13. Statement SHA-256 `003b004d53fa2c03c96cba12bc3f04421ae0d9a8f9fef9352ebcc6ea746160d5` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | In kernel code of the DeepEP version 1 port (the directory of A6) and nowhere else, `T.ld(src, value, sem="volatile")` is one atomic load of the CUDA C++ memory model with the memory order `relaxed`, at the thread scope that its `scope` argument denotes under A1, clause (c). A call that passes no `scope` has the default of the signature at `9ba8a605`, which is `gpu`, the device scope (E-TS16). Everywhere else `volatile` keeps the weakest treatment (W1; decision of 2026-11-12, section 9, item 9): in every other TileScale kernel, for `T.st`, and for a wait with `semantics="volatile"`. Base Triton's `tl.load(volatile=True)` is not touched (it has no row: decision of 2026-11-21, section 9). The host code of the port, which reads counters through `volatile` pointers of C++, is not kernel code. Nothing is assumed for the scope `cta` (A1) |
| Source or rationale | Documentation: the note of the port, "Queue semantics: senders update `channel_tail_idx` with release semantics; receivers poll heads/tails with acquire/volatile loads to ensure visibility across PEs." (E-TS17). TS-API lists `volatile` among the semantic strings and defines none (E-TS13). Not stated: what a `volatile` load is. The note gives a purpose and no definition, and it names no scope. Why the kernels need it: under W1 the load is plain and races with the peer's store of the offset word, LIT-b12 (marked N). What the entry does not give is in I9: none of the calls passes a scope |
| Affected kernels | K25 `dispatch_main`, `DD:432` and `DD:434`; K26 `cached_dispatch_main`, `DD:674` and `DD:676`. Each loads a local word of `channel_start_offset` or `channel_end_offset` after a `T.wait_ne` on the same word, and none passes a scope. These are all occurrences of `sem="volatile"` in the directory (text search). The words are stored at `DD:314`, `DD:316`, `DD:584` and `DD:586` with `scope="sys"` and `sem="relaxed"` |
| Beyond documentation | That the undefined word `volatile` denotes an atomic load with relaxed order, in these two kernels and nowhere else |
| Event interface | `Event.access .load p (.atomic s .relaxed)`, with `s` the scope of the call: `.gpu` for the four calls of the port |

### A8 `p2p_native_atomic_supported`

| Field | Value |
| --- | --- |
| Name | `p2p_native_atomic_supported` |
| Class | semantic source. It is a property of the platform; the two classes of ticket S5.3 have none for that, and S5.1 decides |
| Status | Registered by the user's decision of 2026-11-13. Recorded in `stdout.log` of `internode-logical-rs06-001` (`native atomics 1` on one NVLink pair) and `internode-logical-rs06-2x2-002` (`native atomics between visible devices: 0-1:1 0-2:0 0-3:0 1-2:0 1-3:0 2-3:1` across four GPUs), while `env.json` does not record it across batches (see §10 closure table). Statement SHA-256 `56e693af66a4c1393b5e49dd07fb4dbc0b1bf351e8239c41874e2f13ab5e20f4` (pinned by `scripts/check_registry_affected_kernels.py`). Statement amended by the owner on 2026-12-15 (owner list 34 item 5, (a)-4; sign commit by the coordinator under owner list 37 item 2): runs whose ledger row or Affected kernels entry conditions its application on A8 also record the attribute. |
| Statement | On the platform of a run, for every object in GPU memory that GPU threads of more than one GPU access and on which a kernel performs an atomic operation at system scope, the attribute `cudaDevP2PAttrNativeAtomicSupported` is 1 between each accessing GPU and the GPU where the object resides. By E-CU5 such an operation, in particular a system-scope atomic on memory of another GPU, is then atomic at system scope. The property belongs to the platform and does not follow from the string `sys`; it is assumed, and every GPU run of a kernel whose theorem names this entry, or whose ledger row or Affected kernels entry here conditions its application on this entry, records the value of the attribute for the devices of the run. Nothing is assumed for an object that a CPU thread accesses, or for a scope other than the system scope |
| Source or rationale | Documentation: "An atomic operation is atomic at the scope it specifies if" it specifies the system scope and "it affects an object in GPU memory, only GPU threads access it, and" the value of `cudaDevP2PAttrNativeAtomicSupported` "between each accessing srcDev and the GPU where the object resides, dstDev, is 1, or only GPU threads from a single GPU concurrently access it." (CU-MM, E-CU5). The front end names the same condition for one kernel: "NOTE: this function should only be called with atomic support. memory over PCI-e does not support atomic r/w. DON'T use this function on such platforms." (TD-KCO, docstring of `barrier_all_intra_node_atomic_cas_block`, lines 155–157). Not stated: that any platform has the attribute. D5, A1 and A2 say which operation a call is and not when it is atomic (I10). Why the kernels need it: where the attribute is not 1, a system-scope operation on a word that two GPUs access is not atomic at that scope, and it is in a data race with every concurrent access from the other GPU (E-CU2). The litmus rows LIT-a03, LIT-a06, LIT-a07, LIT-b01 and LIT-b12 state their outcome "if P-ATOM" for this reason |
| Affected kernels | Every system-scope atomic of the target sets on a word that two GPUs access. Triton-distributed: K1 `dl.notify` with `comm_scope="intra_node"` (A2), `T01:109–116` (word of the peer rank) and `T01:139–146` (own word, on which the producer of another rank waits); K11 `CO:162` (word of rank `thread_idx`) and `CO:166` (own word, which the other ranks swap), tutorials 05 and 06; K16 `CO:177` (store to rank `thread_idx`) and `CO:178` (load of the own word that the other ranks store), in K15, tutorial 06 (I10: by the decision of 2026-11-21 K15 is kept as proved under this entry and is not claimed on a platform that selects it). DeepEP version 1 port: `T.st` with `scope="sys"` to a peer, `DD:314`, `DD:316`, `DD:412–418` (K25), `DD:584`, `DD:586`, `DD:654–660` (K26), `DC:218–224` (K28); `T.st` with `scope="sys"` of a local head word that the peer's wait reads, `DD:511`, `DD:740`, `DC:265`; `T.ld` with `scope="sys"` of a local tail word that the peer stores, `DD:453`, `DD:695`, `DC:253`; the waits of A6. D2 `all_to_all_v_2d_kernel` uses the K11 release CAS at CO:162 and acquire CAS at CO:166. D4 `reduce_topk_reduce_scatter_a2a_intra_node_kernel` calls K11 at D4:619, with the release CAS at CO:162 and acquire CAS at CO:166. D5 `reduce_topk_allreduce_kernel` in `moe_reduce_ar` uses the system-scope release at D5:617 and acquire at D5:621 on `topk_done`. Not affected: the kernels of tutorials 02 to 04, 07 and 08 use NVSHMEM routines or the device scope (text search of the tutorial files for `sys` and `intra_node`, and section 5 of `EventControlFlow.md`); the `volatile` loads of A7 are at device scope. Outside the sets, calls with `sys` on symmetric flag words, not traced further: `RS:313`, `RS:322`, `RS:334`, `RS:428`. The 49 signed statements listed by name in the census of #1653 (the six K1 statements of `T01.Fixed.WholeBridge` and `T01.Fixed.WholeJudgment`; `T05.BF16.source_model` and `T05.BF16.source_ordered_launch` of K10; `T05.BarrierSpec.k11BarrierLaunch_correct` of K11; the six statements of `T06.FullHost` and `T06.FullHostNegative`; the three statements of `T06.Proofs.FallbackBarrier`, the eight statements of `T06.Proofs.FallbackBarrierN`, and the eight statements of `T06.Proofs.FallbackBarrierNJudgments`; `AllToAllVdev2DOffset.FinalMemory.headline` of D2; the three `a2a_*` statements of the D4 a2a consumer; and the eleven `unified_*`, `scaled_*` and `scaledSource_*` statements of D5) are stated on the event model, where `Scope.sys` covers every pair of agents; their application to a platform is conditioned on this entry, which their theorems, except K10's `source_ordered_launch`, do not take as a premise. Other signed statements of the same kernels are not covered by this sentence. |
| Beyond documentation | A fact about the hardware and the driver of the run, which no front-end document and no proof establishes; a run on a platform where the attribute is not 1 is outside every theorem that names this entry |
| Event interface | No constructor carries it. `Scope.sys` covers every pair of agents (`Scope.covers`), so `Mode.AtomicFor` and `Mode.Pairs` take two `atomic` accesses at scope `sys` from two ranks as atomic with respect to each other. A8 is the condition under which the CUDA C++ model says the same |

### A9 `grid_barrier_cooperative_sync`

| Field | Value |
| --- | --- |
| Name | `grid_barrier_cooperative_sync` |
| Class | semantic source |
| Status | Registered by the user's decision of 2026-11-21. Before it the question was open and the row of section 5.8 was `weakest (W4)`. Statement SHA-256 `519b8d17c3d5a5d8d0909eaee5ddb8a8e3720ee8e6326cf5f9a42ac8c4bf62bb` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | In a kernel launched as a cooperative grid, a call of `common_ops.barrier_on_this_grid`, through either of its two callees (`cooperative_barrier_on_this_grid`, `unsafe_barrier_on_this_grid`), is a rendezvous of all thread blocks of the one kernel launch: the k-th call returns in a block only after every block of the launch has made its k-th call. Every access that a thread of any block performs before the call is ordered before every access that a thread of any block performs after it. Nothing is assumed for a kernel that is not launched as a cooperative grid, for a direct call of one of the two callees, for blocks of another launch or of another rank, or for what an NVSHMEM routine after the barrier covers |
| Source or rationale | Documentation: the docstrings of the two callees, quoted in section 5.8: "triton implementation of cooperative_group::thid_grid().sync()" and "triton implementation of cooperative_group::this_grid().sync()", each with "WARNING: use with care. better launch triton with launch_cooperative_grid=True to throw an explicit error instead of hang without notice." (TD-KCO, lines 62–64 and 110–112). The wrapper has no docstring. Not stated: any ordering, and that the Triton implementation has the meaning of the function it names. Why the kernels need it: under W4 the call has the semantics of its body, in which one thread of each block polls the arrival word with `ld_acquire`, a plain load (W1), while the other blocks update that word with `atomic_add`; by I1 this is a data race, so every kernel that calls the wrapper is undefined (an inference from `CO:61–142`; nothing was run). No litmus row has this form |
| Affected kernels | AST call-graph trace (vendored `bench/dist/`): `barrier_on_this_grid` reached by D2 (`D2:all_to_all_v_2d_kernel`, `D2:all_to_all_v_2d_kernel_v2`); D3 (`D3:all_to_all_v_2d_inter_node_kernel`); D4 (`D4:reduce_topk_reduce_scatter_a2a_intra_node_kernel`); D5 (`D5:reduce_topk_allreduce_kernel`); D6 (`D6:_copy_and_reset_and_barrier_all_kernel`); direct `cooperative_barrier_on_this_grid` (outside A9 wrapper scope) reached by D4 (`moe_utils.calc_gather_scatter_index_v2_kernel`); none reached from T01, T02, T03, T04, T05, T06, T07, T08, D1. The K-M rows of [MoEInventory.md](MoEInventory.md#per-function-census-observed-calls) that call the wrapper are the six kernels above (eleven calls at the TD pin): D2 `all_to_all_v_2d_kernel`, [L273](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py#L273); D2 `all_to_all_v_2d_kernel_v2`, [L359](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py#L359), [L381](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py#L381), [L409](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py#L409); D3 `all_to_all_v_2d_inter_node_kernel`, [L178](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L178), [L273](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L273), [L308](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L308); D4 `reduce_topk_reduce_scatter_a2a_intra_node_kernel`, [L617](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_rs.py#L617); D5 `reduce_topk_allreduce_kernel`, [L624](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/moe_reduce_ar.py#L624); D6 `_copy_and_reset_and_barrier_all_kernel`, [L62](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py#L62) and [L82](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py#L82). The inventory records that the launches of all six pass the cooperative options and does not assume what those return on a device, so that the launch is a cooperative grid is a launch precondition (#1698). Not covered by A9's wrapper-only Statement: the two direct calls of `cooperative_barrier_on_this_grid` in `kernels/nvidia/moe_utils.py` (pin lines 258 and 291; vendored `bench/dist/moe/moe_reduce_rs/moe_utils.py:261,294`), which the AST call graph traces from D4 `run_moe_reduce_rs` → `calc_gather_scatter_index_v2_triton` → `calc_gather_scatter_index_v2_kernel` (unproved input-routing/index helper not covered by or depended on by D4's signed A2A/ring consumer proofs; owned by project owner under `#1590` and `#1698`, see §10 closure table). No tutorial 01 to 08 reaches the wrapper (confirmed by AST trace: `reduce_scatter.reduce_scatter_ring_push_1d_intra_node_rma_kernel` at `RS:434` is unreached by T06/T08). External un-vendored callers outside proof targets occur in `CO` (lines 217 and 224) and non-target files. |
| Beyond documentation | The ordering itself, and that the Triton implementation has the meaning of the function that its docstring names |
| Event interface | `Event.bump` and `Event.wait` on one counter of the launch, in an `atomic` mode at scope `gpu` with a release side on the arrival and an acquire side on the return, so that `SyncEdge` holds between any two blocks of the rank. `Counter.rendezvous id` is the nearest kind; its docstring speaks of several ranks, and S2.6 fixes the kind |

**Claim boundary (DL-13, [#1698](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1698)).** Rows that use A9 (D2–D6) hold only for a kernel launched as a cooperative grid, where A9 assumes that `barrier_on_this_grid` is a memory-ordering rendezvous of all blocks of the launch; the non-cooperative fallback is not covered, and the project does not check that the host launches a cooperative grid.

### A10 `deepep_v1_calls_read_by_main_rows`

| Field | Value |
| --- | --- |
| Name | `deepep_v1_calls_read_by_main_rows` |
| Class | semantic source |
| Status | Registered by the user's decision of 2026-11-21. Statement SHA-256 `d93d4d261d529bb1149e523b7d692dded045a8bb40a09ff71fc89cc55195dc55` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | A call in kernel code of the DeepEP version 1 port (TileScale at `9ba8a605`, the directory of A6) is read by the row of the same name of section 5.5, whose documentation is at `71e7145`, where the signatures fit: every argument that the call passes is a parameter of the function of that name at `71e7145`, and every parameter that it omits has the same default at both commits. Where the signatures or their documentation differ, this is assumed. (a) The waits `T.wait_ge` and `T.wait_ne`, which have no scope and no semantics parameter at `9ba8a605`, take those of A6. (b) Their `peer` argument, which no text at `9ba8a605` describes, is read as TS-API describes it at `71e7145`: "A non-negative `peer` remaps the polled address to that peer." The entry gives a call the treatment of its row and nothing more: a row that is weakest stays weakest for the port. A name of the port that has no row in section 5.5 gets nothing from this entry |
| Source or rationale | Documentation: the rows of section 5.5 and their evidence, all at `71e7145` (TS-API, TS-COMM, TS-SYNC; E-TS3, E-TS5, E-TS6, E-TS8). At `9ba8a605` the reference page does not exist (E-TS16), and where a docstring exists its wording can differ, as for `barrier_blocks` (E-TS19). Not stated: that the documentation of `71e7145` describes the code of `9ba8a605`; `71e7145` is on another branch and is neither an ancestor nor a descendant of it (`DeepEPInventory.md`, section 4.2, which also records that the calls of the port fit the signatures of `71e7145`). Why the kernels need it: every row of section 5.5 cites `71e7145`, so without the entry no row, and with it neither A1, clause (c), nor the rule on `nc=True`, applies to any call of K23 to K28 |
| Affected kernels | Every kernel of the port that calls a name with a row: K23 to K28. The names are `T.st`, `T.ld`, `T.put_warp`, `T.wait_ge`, `T.wait_ne`, `T.sync_blocks` and `T.barrier_blocks`; the lines are in section 5 of `EventControlFlow.md`, for example `DD:61`, `DD:66`, `DD:68`, `DD:70` and `DD:99` in K23, `DD:201` and `DD:208` in K24, `DC:36` and `DC:39` in K27. For `st`, `ld`, `put_warp`, `sync_blocks` and `barrier_blocks` the fit of parameters and defaults was read on 2026-11-21. Names of the port without a row: `T.sync_threads` and `T.sync_warp` (A4, A5), `T.shuffle_elect`, `T.warp_any`, `T.tvm_warp_shuffle`, `T.warp_reduce_sum`, `T.thread_return` and the other base TileLang names; `T.copy` and `T.clear` are called without a PE argument, for which the row `copy` is not written |
| Beyond documentation | That documentation written for another commit, on another branch, describes the calls of the port |
| Event interface | None of its own: each call has the event of its row |

### A11 `deepep_v1_cta_scope_is_block`

| Field | Value |
| --- | --- |
| Name | `deepep_v1_cta_scope_is_block` |
| Class | semantic source |
| Status | Registered by the user's decision of 2026-11-27. [Decision on #636](https://github.com/VeriInfra-Lab/VeriTile-2/issues/636#issuecomment-7206156826). Statement SHA-256 `e28275d89a6791a805f304f286e8b756601d0e0c67c84786bc399e9d74ab23da` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | Within TileScale `9ba8a605d347f600a95d0275e2639cb00122c084`, directory `examples/distributed/deepseek_deepep/intranode/`, including the #636 variant of that port, the `cta` scope argument of a port `T.ld` or `T.st` denotes `cuda::thread_scope_block`. Each covered call is one atomic load or store at block scope. A1(c) supplies the order from the operation’s semantics argument: acquire for these loads and release for these stores. A11 excludes all other semantics strings with `scope="cta"`. |
| Source or rationale | Not stated: E-TS13 records that the source accepts `cta`, but the documentation gives it no block-scope atomic meaning. Why the kernels need it: under W1 and I1, conflicting accesses to K28’s three CTA-shared arrays can race. In particular, no happens-before edge (`HB`) runs from warp 0’s publication of `shared_channel_tail_idx` to the reduction warps’ reads of the published slots. The [compilation record](../../experiments/interp_gpu/deepep_v1/CombineVariant.md) shows the instructions emitted for the variant. |
| Affected kernels | K28, `combine_main` (text search). The original calls are DC 255, 284 and 286. The variant also spells out the acquire loads at DC 247/261/262 and the release stores at DC 343–345/350. |
| Beyond documentation | The scope mapping is an assumption restricted to this port directory and pin. A1 retains its existing domain. |
| Event interface | A covered load at `p` yields `Event.access .load p (.atomic .cta .acquire)`; a covered store yields `Event.access .store p (.atomic .cta .release)`. This scope mapping supplies no ordering edge between distinct blocks and no DRF conclusion. |

### A12 `t05_current_stream_order`

Shared local stream-scheduling premise, signed by the owner on 2026-12-18 under owner list 46 item 2 ([#1790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1790), package [PR #1837](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1837) head `a65e58926`). Clauses 1 and 2 are the two B3(b) entries below, which keep their typed guards, uses and evidence. Count A12 and both B3(b) entries once.

> For a source invocation, a rank r can rely on the following local stream-scheduling handoffs only. Each use identifies its source site, the issuing rank, the actual streams, the actions and the completion and start boundaries. All endpoints belong to r, including operations on peer addresses.
>
> 1. Current stream. If distinct actions A and B are submitted in that order to the same actual CUDA stream of r, B starts only after A's stream-ordered local work completes. A local host consumer B may instead follow a successful explicit host synchronization independently established to cover the prefix containing A. Mere submission, host return, rank equality or two current-stream queries without an identity proof do not suffice.
> 2. Stream join. For two distinct actual CUDA streams s and t of r, a call to `t.wait_stream(s)` by r covers every operation r submitted to s before that call. Each must complete before the first subsequent submission on t starts. Later operations on t follow by clause 1. The join gives no order for later submissions on s or earlier submissions on t. Each use identifies the call and covered prefix. No other incoming cross-stream edge is supplied.
> 3. T05 use of clause 1. On the ordinary path at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, each rank submits its peer copies, K11 and K10 to one local stream. Every copy that rank submitted completes before that rank's K11 lanes start. All those lanes return from the final CTA barrier before its K10 tiles start. The system-scope CAS release/acquire between ranks requires its own justification.
> 4. Fixed D6 use of clause 1. Each rank calls `torch.distributed.all_gather_into_tensor` with `async_op=False` in `gather_input` and submits `kernel_consumer_m_parallel_scatter_group_gemm` on that same current stream using the gathered buffer. Output use on that stream follows the collective's local output-use contract. The function returning to the host does not establish CUDA completion. A20 separately states the values at the consumer loads.
>
> For an event-model handoff use initially zero, fresh private words of r, disjoint from source inputs, outputs, payload, synchronization and all other live bookkeeping. Each required participant releases a GPU-scope increment after its local completion. Before the first covered local start, a GPU-scope acquire waits for the checked count. For a join count every covered dynamic completion. The T05 copy engine releases one increment for its finished loop and each K11 lane releases one after the CTA wait, on separate words for the two handoffs. Neither source operations nor observations use the words. A value-only consumer theorem has no synthesized scheduling edge.
>
> Each operation's own contract defines completion. No cross-rank order, collective completion, remote completion or visibility, signal atomicity, independent memory synchronization, progress, race freedom or termination follows from this premise alone. D4 concurrent launches and Q7 within-launch entry order remain outside its scope.

| Field | Value |
| --- | --- |
| Name | `t05_current_stream_order` |
| Class | semantic source |
| Status | Re-signed by the owner on 2026-12-18 (owner list 46 item 2 ([#1790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1790), package [PR #1837](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1837) head `a65e58926`)). Statement SHA-256 `4a2ab7eba19869cae59411f68ad99751fd3b9de58433fd4f7bbd2d81a4968b53` (pinned by `scripts/check_registry_affected_kernels.py`). First accepted by the user on 2026-11-27. [T05 single-launch decision](https://github.com/VeriInfra-Lab/VeriTile-2/issues/664#issuecomment-7215198422) · [Decision on rank-local scope and the counterexample](https://github.com/VeriInfra-Lab/VeriTile-2/pull/675#issuecomment-7219845498). previous Statement SHA-256 `8fe949b832eb4f143e195145012183955ab39e957d0604a1303d2928613b9622`. |
| Statement | Quoted above the table. The T05-only Statement it replaces had SHA-256 `8fe949b832eb4f143e195145012183955ab39e957d0604a1303d2928613b9622`. |
| Source or rationale | The host selects its current stream and issues the three operations in sequence. The copy loop selects each peer and writes the sender's slice into that peer's scatter buffer. K10 uses the same stream. [T05 copy loop and host calls](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py#L175-L221) · [K10 stream context](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py#L136-L141) · [K11 CAS and CTA barrier](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L168) · [CUDA stream ordering](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-stream-ordering) |
| Affected kernels | K11, `barrier_all_intra_node_atomic_cas_block`, and K10, `kernel_ring_reduce`, in this T05 host invocation. |
| Event interface | Each rank has two model-private words, initially zero and disjoint from the input, scatter buffer, CAS flags and output. After the last copy, its copy engine adds one with GPU release to the first word. K11 lanes wait for one with GPU acquire. Each K11 lane adds one with GPU release to the second word after its CTA wait; local K10 tiles wait with GPU acquire for the full lane count. The two words are disjoint from all source cells. No source segment or K11 operation reads or writes either word, and `Output` reads only output cells. It orders nothing between ranks: the two words of rank r are private to rank r, and the only inter-rank ordering in T05 is the K11 system-scope CAS release/acquire pair. |
| Beyond documentation | The named premise covers the representation of same-stream completion by these local operations. The one-CTA K11 uses model PID `[0]`, the copy engine uses a distinct local proxy `[1]`, and K10 block `b` uses `[b+2]`. Each rank has its own stream and words. The inter-rank payload path also requires the original system release/acquire CAS pair. Physical BF16 agreement with the real-valued S7 result remains an unproved obligation of [#157](https://github.com/VeriInfra-Lab/VeriTile-2/issues/157) and [#158](https://github.com/VeriInfra-Lab/VeriTile-2/issues/158). |

The T05 pilot represents each sender's copy loop by one physical segment. It reads
that sender's input for each destination and writes the corresponding disjoint
scatter shard. In the default K10 grid, one CTA reduces each 256-by-64 tile.
For destination rank `r`, the left fold starts with sender `(r + 1) mod n`
and visits every sender once. The initial state supplies the input shards,
zero CAS flags and zero stream words. The proof permits arbitrary initial
scatter contents. [Copy addresses and frames](../../tests/lean/dist/Tutorial05HostCopy.lean) · [K10 indexing and reduction order](../../tests/lean/dist/Tutorial05K10.lean)

The source-facing theorem `Whole.t05` takes an ordinary invocation of the
pinned program. Its trust report lists A3 (spin loops), A8 (native peer
atomics), and A12 (`t05_current_stream_order`). The underlying machine theorem
`Whole.model_t05` proves the ordered S7 result for every complete execution and
exhibits a complete race-free execution whenever the CTA has at least as many
physical lanes as ranks. The two-rank, 128-lane client starts with zero-valued
scatter cells and reads back 3/4 and 5/8. The two-rank counterexample deletes
the whole receive CAS loop, including the system-acquire wait `w1` and the
relaxed reset `s0`. A K10 tile can then read a peer shard before its sender
writes it. Separately, `Stream.relaxedCASNoDirect` retains the receive loop
in its local event trace and weakens only the wait to relaxed. The release
and that wait then have no direct happens-before edge on the payload.
[Public theorem and clients](../../tests/lean/dist/Tutorial05.lean) · [Whole-loop deletion](../../tests/lean/dist/Tutorial05NoAcquire.lean) · [Relaxed-wait endpoint proof](../../tests/lean/dist/Tutorial05Stream.lean)

A second control keeps both CAS loops and skips just the copy-completion wait
for K11 lane zero of rank one. That lane publishes its flag before rank one's
copy, so rank zero can observe it, complete its CTA barrier and stream wait,
and read the stale peer shard. Rank one's first copy then conflicts with the
read. `Whole.copy_wait_matters` checks all 32 steps and the original launch's
race freedom on the same inputs. [Copy-wait schedule](../../tests/lean/dist/Tutorial05NoAcquire.lean)

### B3(b) `same_rank_current_stream_order`

Semantic-source entry #729, approved verbatim in the
[decision on the draft](https://github.com/VeriInfra-Lab/VeriTile-2/issues/729#issuecomment-7249096504).
Since 2026-12-18 this entry is [A12](#a12-t05_current_stream_order) clause 1 (owner list 46 item 2 ([#1790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1790), package [PR #1837](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1837) head `a65e58926`)).
The quote below is its historical text, kept with its hash and typed guard
for replay; the uses below are uses of A12 clause 1.

> For any rank r, any actual CUDA stream s of that rank, and any two distinct actions A and B issued by that rank in a source invocation, same-rank current-stream order means that if B starts, A's stream-ordered local work has already completed; the event model may enforce this order in the following cases only: A and B are submitted in that order to the same actual stream s; or A is submitted to s and B is a local host consumer executing after a successful explicit host synchronization independently established to cover the submitted prefix of s containing A. The use must identify the source site, both actions, the issuing rank and the stream, and establish the corresponding ordering condition. Mere host submission or return, equal rank alone, or two calls to a current-stream accessor without establishing the same actual stream do not suffice.
>
> Represent the admitted local completion-to-start handoff using fresh model-private words belonging to rank r, disjoint from source input, output, payload, synchronization and other live bookkeeping cells, with matching GPU-scope release increments and acquire waits at the specified completion and start boundaries. When completion requires several local participants, the release increments follow the required participants' completion and the wait uses their checked count. These are bookkeeping occurrences only; no source operation or output observation uses the private words. The source operation's own contract determines what its completion means; the premise does not assert eventual completion, progress, a stronger memory-operation contract, or remote transfer completion by itself.
>
> It orders nothing between ranks. The two endpoints and their private bookkeeping belong to the same issuing rank r, including when an action accesses a peer's address. Any inter-rank edge, collective completion, remote visibility, signal atomicity, release/acquire synchronization or other memory guarantee must be justified independently by the corresponding source operation and model rule. This assumption does not establish race freedom or termination. D4 (concurrent launches on different streams) and Q7 (entry order within a launch) are excluded. No cross-stream edge, including the incoming edge of an explicit wait on another stream, is supplied by this assumption; any such edge requires its own independently justified semantics.

| Field | Value |
| --- | --- |
| Source or rationale | B3(b), [#729 draft](https://github.com/VeriInfra-Lab/VeriTile-2/issues/729#issuecomment-7249066274); [CUDA stream ordering](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-stream-ordering). |
| Affected kernels | K1, K6, K10, K11, K12; Triton-distributed tutorials 01, 04, 05, 06, 07, 08; D1 `all_to_all_single_2d_kernel`, D1 `cp_from_recv_buf`, D6 `kernel_consumer_m_parallel_scatter_group_gemm`. |
| Event interface | [CurrentStreamOrder](../../VeriTile/Dist/CurrentStreamOrder.lean): actual stream identity, distinct dynamic actions and submission order or a covering successful host-synchronization witness with a named device/stream, submission, call, matching return and consumer positions. One private per-handoff word and a distinct same-rank completion roster; one GPU release add per required participant, GPU acquire ge wait for the roster length. |
| Beyond documentation | A named conditional semantic-source premise, `u.Admitted ∧ ordered u`, with opaque `ordered : Use → Prop`. As for A12, it guards [the source marker insertion plan](../../VeriTile/Dist/CurrentStreamOrder/Source.lean), not arbitrary completion/start predicates. The source interpreter establishes the actual host history, completion/start cuts, complete disjoint footprint and roster; this is not an independent collective/remote-memory rule or a full translation-correctness theorem. |
| Text identity | SHA-256 `ca597c79320af8a1774e81a41996ac3d368aa425c44bdb94d959f360e8946df6`, computed on the three UTF-8 paragraphs separated by two LF bytes with no trailing LF (pinned by `scripts/check_registry_affected_kernels.py`). |

#### Uses of the general entry

Source links are to the pinned Triton-distributed revision
`7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, except the D1 repaired-wrapper
row and the T07 (fixed) repaired-listing row, which cite the repository's
`all_to_all_single_2d_fixed.py` and `07-overlapping-allgather-gemm-fixed.py`. Each row is one
handoff site in the indicated selected source path. Rank `r` is the
rank executing/submitting both actions, **not** the owner of a peer pointer.
The corresponding [Lean clients](../../tests/lean/dist/CurrentStreamOrder.lean)
are parametric in this rank, actual stream tokens and submission positions
(and in the host case, the independently established synchronization
coverage). For T05 the endpoint agents are the existing copy-engine, K11
lane and K10 tile agents; for the other sites the rank-level endpoints
identify the source issuers, not a claim that each whole launch is one
physical completion participant. A concrete translation supplies the
actual required local agent roster.

| Source | Ordered actions and site | Issuing rank | Actual stream | Qualification | Lean check |
| --- | --- | --- | --- | --- | --- |
| T05 | [T05:180–205 → 216](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py#L180-L216); local copy loop → K11 entry | `r` (issuer) | `stream` (207) | A12; copy-engine proxy → K11 lane | `t05CopyToK11_checked` |
| T05 | [K11 final CTA wait](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L168); [T05:216 → 219](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py#L216-L219); K11 completion → K10 tile entry | `r` (issuer) | `stream`; [K10 context](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py#L136-L141) | A12; every required K11 lane contributes to the checked count | `t05K11ToK10_checked` |
| T06 | [T06:333–338 → 344](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L333-L344); intra-node scatter → barrier | `r` (issuer) | `stream` | Selected scatter path; barrier semantics independent | `t06ScatterToBarrier_checked` |
| T06 | [T06:349–354 → 366–374](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L347-L374); ring reduction → K12 put | `r` (issuer) | `reduction_stream` | Nonlocal-slice branch; not remote delivery | `t06ReduceToPut_checked` |
| T06 | [T06:349–354 → 359–363](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L347-L363); ring reduction → local copy | `r` (issuer) | `reduction_stream` | Local-slice alternative; no peer handoff | `t06ReduceToLocalCopy_checked` |
| T06 | [T06:398 → 405–406](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L398-L406); local world-barrier completion → final ring reduction | `r` (issuer) | `stream` | World barrier has independent semantics; `t06_shard_barrier_to_reduce_checked` ties `ShardBarrier.barrierToReduceUse` to the CTA-level proxy → reader check | `t06BarrierToFinalReduce_checked`, `t06BarrierProxyToReaderCta_checked` |
| T07 | [T07:325–331 → 333–334](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/07-overlapping-allgather-gemm.py#L325-L334); copy → host signal write | `r` (issuer) | `intranode_ag_stream` | Pinned original only (diagnosis); the repaired variant (#1315 (a2)) has no such hop; signal can reside on a peer | `t07CopyToSignal_checked` |
| T07 | [T07:351–357 → 359–360](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/07-overlapping-allgather-gemm.py#L351-L360); forwarding copy → host signal write | `r` (issuer) | `intranode_ag_stream` | Pinned original only (diagnosis); the repaired variant (#1315 (a2)) has no such hop; incoming peer wait independent | `t07ForwardToSignal_checked` |
| T07 | [07:507–509](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/07-overlapping-allgather-gemm.py#L507-L509); workspace copy → host signal write | `r` (issuer) | actual current stream | Pinned original only (diagnosis); the repaired variant (#1315 (a2)) has no such hop; identity must be established | `t07LocalCopyToSignal_checked` |
| T07 (fixed) | [07-overlapping-allgather-gemm-fixed.py:372 → 379–387](../../bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py#L372-L387); `await_forward` → `put_segment_signal` | `r` (issuer) | `intranode_ag_stream` | Repaired relay path; `await_forward` acquires K18's signal (E-NV11) and `put_segment_signal` bundles payload + signal via `putmem_signal_block` (E-NV8); same-stream order only; `relayStreamUse_eq_t07AwaitToPut` ties this use to the proof's | `t07AwaitToPut_checked` |
| T08 | [T08:422–423](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L422-L423) → [519–522](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L519-L522); reduce-scatter → local host verification | `r` (issuer) | `rs_stream` on rank r's synchronized device | [Successful device-wide `torch.cuda.synchronize()` at 515](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L515) covers the submitted prefix (see justification below); 424 is excluded | `t08ReduceToHostConsumer_checked` |
| T08 | [T08:391](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L390-L391) → [403–415](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L403-L415), same call; event record of `rs_stream.wait_stream(current_stream)` → K19 launch | `r` (issuer) | actual current stream (390); the same stream as in the previous call must be established ([PU:359–365](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/profiler_utils.py#L359-L365) submits every call from one host thread and sets no stream) | The first current-stream submission after the previous call's 424 join in calls 2–20 and 22–120 (a join's own record and wait are excluded only from that join's prefix and successor, as in the T06 clients) | `t08JoinRecordToK19_checked` |
| T08 | [T08:394–396 → 403–415](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L394-L415); fresh counter zero fill → K19 launch, same call | `r` (issuer) | `current_stream` (390) | Every call that `perf_func` ([PU:359–365](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/profiler_utils.py#L359-L365)) makes from [T08:509–512](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L509-L512); the counter is a fresh rank-private tensor, not symmetric | `t08ZeroFillToK19_checked` |
| T08 | [T08:403–415](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L403-L415) of call i → [394–396](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L394-L396) of call i+1; K19 launch → next call's counter zero fill | `r` (issuer) | actual current stream; the same stream as in the previous call must be established ([PU:359–365](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/profiler_utils.py#L359-L365) submits every call from one host thread and sets no stream) | Needed only where the caching allocator returns call i's counter memory to call i+1 | `t08K19ToNextZeroFill_checked` |
| T08 | [PU:363](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/profiler_utils.py#L363) → [T08:403–415](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L403-L415) of call 21; `start_event.record()` → K19 launch | `r` (issuer) | actual current stream; the same stream as in the previous call must be established ([PU:359–365](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/profiler_utils.py#L359-L365) submits every call from one host thread and sets no stream) | The first current-stream submission after call 20's join at 424 (see the T08:424 row of `same_rank_stream_join_order`); the host synchronization at [PU:361](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/profiler_utils.py#L361) is not used | `t08StartEventToK19_checked` |
| RS | [RS:268](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L261-L280) at every stage of call i → [RS:830](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L828-L831) → [105–106](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L105-L106) of call i; ring ready-word waits → ready-word reset | `r` (issuer) | `rs_stream` ([T08:422](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L422-L423); the current stream inside RS) | Ring arm ([RS:807–808](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L807-L808)), one node. The wait's own contract supplies no acquire (W1, E-TD17); the row orders only its completion before the reset | `t08RingWaitToReset_checked` |
| RS | [RS:570](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L565-L570) for every local rank of call i → [RS:830](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L828-L831) of call i; full-mesh ready-word waits → ready-word reset | `r` (issuer) | `rs_stream` (`stream`, RS:565) | Full-mesh arm ([RS:809–810](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L809-L810)). In the repaired module the wait is the `wait_for_gemm_shard` launch at fixed:584–585, on the same stream | `t08MeshWaitToReset_checked` |
| RS | [RS:830](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L828-L831) of call i → [RS:268](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L261-L280) of call i+1; ready-word reset → next call's ring waits | `r` (issuer) | `rs_stream` | Ring arm, one node; call i+1's RS:828 lies between and is not used | `t08ResetToNextRingWait_checked` |
| RS | [RS:830](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L828-L831) of call i → [RS:570](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L565-L570) of call i+1; ready-word reset → next call's full-mesh waits | `r` (issuer) | `rs_stream` | Full-mesh arm; repaired wait as above | `t08ResetToNextMeshWait_checked` |
| T01 | [T01:188 → 191–204](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/01-distributed-notify-wait.py#L188-L204); signal reset (stream-enqueued fill) → K1 launch | `r` (issuer) | `stream` (157) | Intervening collective independent | `t01ResetToK1_checked` |
| T04 | [T04:552–569 → 582–598](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/04-deepseek-infer-all2all.py#L552-L598); K6 dispatch launch → host post-process (split-count & concat reads) | `r` (issuer) | actual current stream | Same-stream submission; every K6 CTA on rank `r` contributes to the checked count | `t04DispatchToHost_checked` |
| T04 | [T04:607–625 → 626–633](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/04-deepseek-infer-all2all.py#L607-L633); K6 combine launch → host slice & comparison read | `r` (issuer) | actual current stream | Same-stream submission; every K6 CTA on rank `r` contributes to the checked count | `t04CombineToHost_checked` |
| D1 | [D1:177–179 → 189–199](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py#L177-L199); all-to-all launch → cp_from_recv_buf launch | `r` (issuer) | actual current stream | Conditional intervening world barrier independent | `d1LaunchToCopy_checked` |
| D1 | [all_to_all_single_2d_fixed.py:184 → 188–203](../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py#L184-L203); host world-barrier completion → `cp_from_recv_buf` launch | `r` (issuer) | actual current stream | Repaired wrapper (`is_intra_node = False`); §5.9 barrier semantics independent; completion roster = the rank's barrier proxy | `d1BarrierToCopy_checked` |
| D6 | [AG:96 → 97](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather.py#L96-L97); full-mesh push copy → signal | `r` (issuer) | `stream` | Selected full-mesh push helper; host writer | `d6FullMeshPush_checked` |
| D6 | [AG:123 → 124](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather.py#L123-L124); full-mesh pull copy → signal | `r` (issuer) | `stream` | Selected full-mesh pull helper; host writer | `d6FullMeshPull_checked` |
| D6 | [AG:155 → 156](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather.py#L155-L156); 1D ring copy → signal | `r` (issuer) | `stream` | Selected ring-push helper; host writer | `d6RingPush1D_checked` |
| D6 | [AG:198 → 199](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather.py#L198-L199); NUMA ring copy → signal | `r` (issuer) | `stream` | Selected NUMA ring helper; host writer | `d6RingPushNUMA_checked` |
| D6 | [AG:290 → 291](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather.py#L290-L291); intra-node forwarding copy → signal | `r` (issuer) | `intranode_stream` | Selected inter-node ring helper; host writer | `d6RingPushInterNode_checked` |
| D6 | [AG:423–430 → 431](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather.py#L423-L431); full-mesh local segment copy → signal | `r` (issuer) | `intranode_ag_stream` | Selected inter-node full-mesh helper; host writer | `d6FullMeshInterNodeLocal_checked` |
| D6 | [AG:441–448 → 449](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather.py#L441-L449); full-mesh received segment forwarding copy → signal | `r` (issuer) | `intranode_ag_stream` | Selected inter-node full-mesh helper; host writer | `d6FullMeshInterNodeForward_checked` |

T06's incoming joins at lines 346, 376, 390 and 424 are cross-stream;
the current-stream entry supplies none of them. They use the separate
`same_rank_stream_join_order` entry below. See [#721](https://github.com/VeriInfra-Lab/VeriTile-2/issues/721)
for the context-construction failure and separate open translation obligations.
The T07 original host writers require the independently reviewed repaired signal path
(W2/I6, §10 item 2); the original host call/import does not itself establish
a matching atomic peer signal, and the split copy-then-signal pattern (`cudaMemcpyAsync`
followed by a separate signal: host `set_signal` in the pinned original, `nvshmemx_signal_op`
in the earlier repaired listing) depends on a cross-engine remote visibility guarantee that
NVSHMEM 3.6.5 does not document. The repaired [07-overlapping-allgather-gemm-fixed.py](../../bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py) replaces both remote intra-node copy + signal
pairs with a single `put_segment_signal` (`putmem_signal_block`, E-NV8), leaving only the
standard B3(b) same-stream `await_forward` → `put_segment_signal` relay use (`t07AwaitToPut_checked`;
`relayStreamUse_eq_t07AwaitToPut` shows it is the use the proof assumes). Its local-only bootstrap
copy + signal (544–545) is folded into the proof's initial state; no theorem instantiates a B3(b)
use for it, and the `t07LocalCopyToSignal_checked` row above covers the pinned original's 507–509
site, not this one. The T07 (fixed) row was signed verbatim by the user on 2026-12-10 together with the T07 statements
(sign package T07, [#163](https://github.com/VeriInfra-Lab/VeriTile-2/issues/163), items S2 (i) and (乙)); the three T07 rows of the pinned original stay registered as
original-variant diagnosis (item S2 (ii) (a)). D6's selected helpers are reached by
[the actual dispatcher](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py#L424-L448); the separate
[host setup helper at 320–327](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py#L320-L327) is not the active
Triton setup at 428 and is not counted as an active row. D6 host-writer
admission also requires the actual enqueue condition. Incoming cross-stream
waits, inter-rank visibility, signal modes, and collective completion remain
independent. T08's return at 426 and queued `current_stream.wait_stream(rs_stream)`
at 424 are not blocking host synchronizations, and the GEMM and reduce-scatter
streams are not identified by this entry.

The eight T08 and RS rows after `t08ReduceToHostConsumer_checked` are the
repeated-call handoffs of [#1274](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1274)
for the K19 counter and ready words. Call i is any call that `perf_func`
(PU:359–365) makes from T08:509–512, and call i+1 the next. Each row orders two
actions on one stream of rank r; the current stream and `rs_stream` are not
identified with each other, and the join at 424 is the T08:424 row of
`same_rank_stream_join_order`. The fixed:L lines are those of
[`reduce_scatter_mesh_fixed.py`](../../bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py).
These rows order nothing that a peer writes into rank r's ring flags or
scatter buffers across calls.

**T08 host-wait coverage.** In the pinned ordinary invocation,
[`initialize_distributed`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L469-L473) sets the current CUDA device to
[`LOCAL_RANK`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L339-L346).
[`rs_stream = torch.cuda.Stream(priority=-1)`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L493-L497)
uses that device (the default device argument selects the current device,
per [PyTorch 2.9 `Stream`](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.Stream.html)).
The stream is stored in the context and [retrieved for the producer](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L367-L371).
The selected reduce-scatter submission at 422–423 precedes the host
synchronization at 515; the actual consumer is the assertion at 519–522.
With the rank's device still selected at that call,
[`torch.cuda.synchronize(device=None)`, PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.synchronize.html)
blocks until work in all streams on the current device completes.
Thus on successful return it covers the earlier submitted prefix of
`rs_stream` on that same device. The Lean T08 witness fixes the
device target and site 515: it checks the identified stream/action
submission **before** the call, the matching successful return **before**
the identified consumer, and the target rank. The concrete source
interpreter must establish that the recorded host occurrences are those
of the actual invocation; a device change, an unrelated host return or
merely enqueueing the join at 424 cannot be used as that witness.
The preceding collective has its own independent contract.

All named row checks instantiate the same `checked` theorem: it proves
positive eligibility, matching local `SyncEdge` and the actual
`CountingEdge.hb` at supplied history positions, plus the impossibility of
a cross-rank bookkeeping pair. A separate guarded `SourceHandoff`
selects the actual release/wait plan (one release per required participant
and a wait for their roster length). For #756, `GuardedHistory` is indexed
by this plan, the launch, the final configuration of a signed finite run
and its acquire position. Its cuts identify each plan entry's actual
release occurrence and preceding program completion, and the plan's
actual acquire occurrence, in that run's history. `sourceCompletion`
proves HB in precisely this final history, using the selected plan's
cuts and the existing signed counting rule on an add-only prefix.
The guard cannot be bypassed to construct that source artifact, and
`#print_trust_assumptions` reports the named premise both through it and
through a bare or wrapped use of its opaque `ordered` component (once,
not a second registration). A bare component does not prove eligibility.
The unguarded `completionToStart` remains a machine-level theorem, not a
source interpretation.

The T05 copy-to-K11 boundary projection `t05GuardedEdge` constructs a
real four-step run whose issued events are generated from the selected
one-participant plan, then proves the HB edge in that run's final history.
The two-agent mutation `t05BypassLosesEdge` deletes both markers, executes
the same empty boundary segments and proves there is neither the HB edge
nor any realization of the guarded plan in the resulting history.
This is a boundary projection, not a translation of the copy payload or
the whole kernel. The guard does not establish eligibility by itself
and cannot be instantiated with unrelated True/False predicates.
The model-level HB proof uses the actual release/acquire cuts and add-only
history; it does not derive the initial zero, complete roster, exact count
or full footprint from the pinned source. Those and the truth of the
identified source completion cuts are source-translation obligations. Negative tests reject different ranks, distinct actual
streams, reversed submissions, identical action identity, non-synchronizing
host returns/queued stream joins, post-call submissions, incorrect
synchronization target, failed or mismatched returns, consumers before
return, unrelated actions, aliased words and invalid participants.
Separate positive controls exercise both actual-device and actual-stream
host synchronization. No whole-kernel translation, DRF, remote completion
or termination result is claimed for the new rows.

### B3(b) `same_rank_stream_join_order`

Semantic source. The user approved the following text in [#768](https://github.com/VeriInfra-Lab/VeriTile-2/issues/768).
Since 2026-12-18 this entry is [A12](#a12-t05_current_stream_order) clause 2 (owner list 46 item 2 ([#1790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1790), package [PR #1837](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1837) head `a65e58926`)).
The quote below is its historical text, kept with its hash and typed guard
for replay; the uses below are uses of A12 clause 2.

> For any rank r, any two distinct actual CUDA streams s and t of that rank, and a call `t.wait_stream(s)` issued by rank r in a source invocation, same-rank stream-join order means that every operation submitted to s by rank r before the call completes before any operation submitted to t by rank r after the call starts. Operations submitted to s after the call, and operations on t submitted before the call, are not ordered by it. This is the documented behaviour of PyTorch's `torch.cuda.Stream.wait_stream` ("All future work submitted to this stream will wait until all kernels submitted to a given stream at the time of call complete"). A use must identify the source line of the call, the two streams, the issuing rank and the submitted prefix of s that the call covers.
>
> Represent the admitted handoff using fresh model-private words belonging to rank r, disjoint from source input, output, payload, synchronization and other live bookkeeping cells: GPU-scope release increments after the completion of each covered operation of s, and an acquire wait for their checked count before the start of the first later operation of t. Operations submitted to t after that first operation are ordered after it by `same_rank_current_stream_order`; this assumption does not separately provide that order. These are bookkeeping occurrences only; no source operation or output observation uses the private words. The premise does not assert that any covered operation completes, and it does not order operations that the call does not cover.
>
> It orders nothing between ranks. Both streams, every ordered operation and the private bookkeeping belong to the same issuing rank r, including when an ordered operation accesses a peer's address. Any inter-rank edge, collective completion, remote visibility, signal atomicity, release/acquire synchronization or other memory guarantee must be justified independently by the corresponding source operation and model rule. This assumption does not establish race freedom or termination. D4 (concurrent launches on different streams) and Q7 (entry order within a launch) remain excluded, and the premise gives no ordering through any operation of another rank.

| Field | Value |
| --- | --- |
| Affected kernels | Triton-distributed tutorials 06 and 08 |
| Environment | The [pinned environment](https://github.com/VeriInfra-Lab/VeriTile-2/blob/gpu-results/results/dist-env-check-003/env.json) reports PyTorch `2.8.0+cu126`. |
| Source | [PyTorch 2.8 stream documentation](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.Stream.html), read 2026-11-30. The call returns without waiting on the host. PyTorch [records an event on the source and waits on it on the receiving stream](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/cuda/streams.py#L59-L71). The [native binding for Event.wait](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/csrc/cuda/Event.cpp#L138-L146) invokes [CUDAEvent::block, which calls cudaStreamWaitEvent](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/cuda/CUDAEvent.h#L152-L160). |
| Event interface | The [public model](../../VeriTile/Dist/StreamJoinOrder.lean) selects every source submission strictly before the matching call and the first waiting-stream submission strictly afterwards. Both streams and the caller identify the issuing rank. The model uses one fresh, initially zero word per handoff, one GPU release increment per covered dynamic completion and one GPU acquire wait for the exact count, conditional on a later submission. The enclosing translation supplies the actual trace and complete reserved footprint and places the markers at those execution boundaries. |
| Beyond documentation | The opaque source interpretation guards the [marker plan](../../VeriTile/Dist/StreamJoinOrder/Source.lean). The guard neither supplies completions nor justifies orders to later waiting-stream operations. Those orders require `same_rank_current_stream_order`. |
| Text identity | SHA-256 `8dacefd287195d7a5c21e6790fad5ca3bbb40bcb0663b5755825fe505a1b408c`, computed on the three UTF-8 paragraphs separated by two LF bytes with no trailing LF. |

The [T06 and T08 clients](../../tests/lean/dist/StreamJoinOrder.lean) use the actual stream tokens in one invocation. In every row, `r` is the rank issuing the call and both streams belong to `r`. All earlier submissions to the source are covered, including any caller prefix. A join's own CUDA event record and wait share its call position. They are excluded from the call's own prefix and successor. The implementation records distinct dynamic occurrences of repeated source lines.

| Pinned call | Source → waiting stream | Issuer | Covered prefix and first later work on the waiting stream | Lean check |
| --- | --- | --- | --- | --- |
| [346](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L331-L354), each node iteration | `stream` → `ctx.reduction_stream` | `r` | Through this iteration's local scatter (333→282, if overlap is enabled, and 294) and barrier enqueue (344), including previous submissions. The next reduction-stream work is the ring reduction at 349. Completion of the local barrier operation carries only its independently established contract. | `t06_346` |
| [376](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L346-L398), after the loop | `ctx.reduction_stream` → `stream` | `r` | All earlier reduction-stream submissions, including the 346 waits and 349 reductions. If there are multiple nodes this also includes the non-final 366 launches and the final 360 copy. The first subsequent explicit submission on `stream` in the caller is 398; 378–379 return a view. | `t06_376` |
| [390](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L382-L406), on entry to the multi-node helper | `stream` → `ctx.p2p_stream` | `r` | All work already submitted on `stream`, including 426 when called via 424–429. The shown invocation submits no later payload work to `ctx.p2p_stream`. The P2P kernel at 366 runs on the reduction stream. There is no receiving start marker for a history without a later submission. | `t06_390` |
| [424](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L410-L432), at the outer wrapper | `current_stream` from 423 → `ctx.reduction_stream` | `r` | The caller's current-stream prefix before 424. Barrier 426 falls after the call. On the shown nested path the first later reduction-stream submission is the wait at 346 in the first iteration, then the payload launch at 349. | `t06_424` |
| [T08:424](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L422-L426), each call i that `perf_func` ([PU:359–365](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/profiler_utils.py#L359-L365)) makes from [T08:509–512](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L509-L512) | `rs_stream` → `current_stream` from 390 | `r` | All earlier `rs_stream` submissions, including call i's RS:828 barrier; its ring-arm work or, on the full mesh, its `rs_stream` submissions (RS:570 waits, RS:573–579 copies, RS:608 barrier and the RS:632 wait); the ready-word reset at RS:830 → RS:105–106; and those of earlier calls. On the full mesh `ring_reduce` at RS:612 runs on `ctx.reduction_stream` and is covered only through the RS:632 join, which has no row here. In the tutorial geometry ([T08:474](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L474), `M = 16384`; `BLOCK_M = 128` by default) `padded_to_BLOCK_M` returns its input at [356–357](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L356-L357) without a copy for 2 or 4 PEs, so the first later current-stream submission is the event record of call i+1's [T08:391](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/08-overlapping-gemm-reduce-scatter.py#L390-L391) `rs_stream.wait_stream(current_stream)`. Before call 21 it is `start_event.record()` at [PU:363](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/profiler_utils.py#L363), followed by call 21's T08:391 record; after call 120 it is `stop_event.record()` at [PU:366](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/profiler_utils.py#L366). Call i+1's K19 launch at 403 is then ordered by the T08 rows of `same_rank_current_stream_order`. | `t08_424` |

These source paths assume a supplied valid context; [#721](https://github.com/VeriInfra-Lab/VeriTile-2/issues/721) records the independent pinned context-construction fault. D4 and Q7 are excluded at all four T06 sites. The examples prove local eligibility and guard the plan for these calls. Each collective, inter-rank transfer, signal or payload memory effect requires its own rule.

The T08 row orders only rank r's own streams. D4 and Q7 are excluded. It gives no
order between a reset on rank r and a peer's later write to the same cells; the
ring flags and scatter buffers need their own rule ([#1274](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1274)).

**Claim boundary (DL-14, [#272](https://github.com/VeriInfra-Lab/VeriTile-2/issues/272)).** Theorems relying on host stream-order or host-handoff premises (A12, B3(b) `same_rank_current_stream_order` and `same_rank_stream_join_order`, A15, A17, and A18, affecting K1, K6, K10–K12, K17, K18, D1, and D6) prove correctness only conditionally on those named bookkeeping premises and do not verify CUDA stream scheduling, driver synchronization, or PyTorch/copy-engine execution.

### Atomic updates (N5′)

The translation-correctness entry `documented_atomic_update_lowering` (#43,
#608) separates the source operation from the function-valued payload of an
S3 emission. The inventory below is of the actual front ends at main
`c2c38502e` (after the merge of #81). `LanguageExtra.Call.lower` retains the
evaluated operands in an `AccessPlan`; `AccessPlan.observe` projects the
access kind, the optional new value and the optional observed return. Under
`VeriTile/Dist/Frontend/`, `Event.access .update` is built by the add branch
and the successful compare-exchange branch in `LanguageExtra.lean:89–98` (S2)
and by `SiteEvent.event` of `.atomic` in `Segments.lean` (S3, #696). The only
constructor of an `AccessValue.update` payload is `AtomicOp.toValue` in
`VeriTile/Staging/Dist/TritonDistProgram.lean`.

| Source operation | Current lowering and value/return behaviour | Pinned source and admitted reading |
| --- | --- | --- |
| Base `tl.atomic_add` | [`expandAtomicAdd`](../../VeriTile/Triton/DSL/Expansion/Memory.lean#L495) lowers a statement to `Stmt.atomicAdd` (via `ComputeStmt.atomicAdd` in typed source). On the composed path and through `Body.ofKernel`, `cutStmts` cuts it out of its segment and `atomicLanes` emits one `SiteEvent.atomic` per active lane at acq_rel/gpu (#696). The add is at the statement's one dtype, as in upstream `stepStmt` (Q11 (a)); the element cast of #766 is not applied here. | TR-CORE, Triton `v3.5.1`, [atomic_add, lines 2344–2352](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/core.py#L2344-L2352) and the [shared docstring](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/core.py#L2292-L2318) (E-TR1); atomic add returning the old value is documented. |
| Base `tl.atomic_xchg` | [`expandAtomicRMWCore`](../../VeriTile/Triton/DSL/Expansion/Main.lean#L2771) with `RMWOp.xchg`: lowered to `Stmt.atomicRMW`, in the discarded-return statement and `old := ...` / `old = ...` binding forms. The composed elaborator rejects it on the distributed path (Q4 (a) of #696); `Body.ofKernel` keeps it as code, where the projection fails. | TR-CORE, Triton `v3.5.1`, [atomic_xchg, lines 2333–2341](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/core.py#L2333-L2341) and the shared docstring above: atomic exchange returning the old value. |
| Base `tl.atomic_cas` | `expandAtomicRMWCore` with `RMWOp.cas`: lowered to `Stmt.atomicRMW` with expected and replacement operands, in the discarded-return statement and `old := ...` / `old = ...` binding forms. The composed elaborator rejects it on the distributed path at any depth (Q4 (a) of #696). | TR-CORE, Triton `v3.5.1`, [atomic_cas, lines 2322–2330](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/core.py#L2322-L2330) and the shared docstring above: atomic compare-and-swap returning the old value. |
| `atomic_add` (`language_extra`) | [`LanguageExtra.quoteAdd` (225–230) and `AccessPlan.observe` (89–98)](../../VeriTile/Dist/Frontend/TritonDist/LanguageExtra.lean): per evaluated lane, RMW of the old cell with the evaluated operand; return the observed old value, whether bound or discarded. At S3 the add is at the pointer's element dtype, with the operand cast to it (`AtomicOp.atElement`, #766), and requires an integer pointer element (`nat` or `int`); non-integer elements such as `real` have no projection (#793). | TD-API, TD-LEC at `7908e4e` (E-TD8, E-TD14); D5 and A1(a,b). The documentation does not state the returned value; that reading is A1(b). E-TD19: the pointer's element is an integer and the result has the element type. That the operand is added at the element type is an inference from E-TD19 and from E-TR2 for `tl.atomic_add`; no admitted line states it for `atomic_add`. |
| Scoped `tl.atomic_add`, with or without mask | The same add-plan constructor, with the accepted source scope/order and only mask-true lanes. The return for each active lane is its own old value. Inactive lanes evaluate neither address nor operand. In a binding, an inactive lane returns `LaunchArgs.inactive` at its site and lane, a launch parameter like the order parameter (#766). Binding forms carry the explicit side condition `HasActiveLane` / `bindingHasActiveLane` (at least one lane active; #792, option (b)), linked directly to `LanguageExtra.Call.lower` by `lower_memory_bindingHasActiveLane_iff`: with no lane active, the binding fails closed (`none`), while non-binding empty-mask forms emit zero events. For the pinned use at `allgather_group_gemm.py:106, 150–152, 160–161` (`num_blocks = tl.cdiv(M, BLOCK_SIZE)`, `for n in range(pid, num_blocks, 1):`, `off = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`, `mask = off < M`), `blockRangeMask_lane0_active` / `blockRangeMask_hasActiveLane` prove lane 0 is active over `Nat` (leaving out int32 wraparound of `n * BLOCK_SIZE + lane`) whenever `BLOCK_SIZE > 0` and `n < cdiv M BLOCK_SIZE` (discharged by the loop range). At S3 the add is at the pointer's element dtype (#766). | TR-CORE at Triton `v3.5.1` (E-TR1, E-TR2), TD-T08 (E-TD18); A1(d) for the scope/order vocabulary. |
| `atomic_cas` (`language_extra`) | [`LanguageExtra.quoteExpr` (253–284), `Call.lower` (134–168), `AccessPlan.observe` (89–98)](../../VeriTile/Dist/Frontend/TritonDist/LanguageExtra.lean): if old equals expected, one update writes the replacement and returns old; otherwise one load returns old and does not write. The empty CAS spin is separately a grouped wait and successful set, not a function-valued RMW plan. | TD-API at `7908e4e` (E-TD8), D5 and A1(b); A3 for the accepted empty spin. The strong compare-exchange and return interpretation is an admitted reading, not a documented return guarantee. |
| `dl.notify`, `sig_op="add"` or `"set"` | [`DL.notify` (59–64), `DL.Call.lower` (106–126)](../../VeriTile/Dist/Frontend/TritonDist/DL.lean): pattern-b `Event.bump` on the remote word, with `SignalOp.add` or `SignalOp.set` and the release mode selected by the accepted scope. ADD computes `old + amount`; SET writes `amount`. Neither is an `AccessPlan` nor a function-valued S3 payload. | TD-PRIM and TD-API at `7908e4e` (E-TD2, E-TD3); A2 is the named atomicity, scope, ordering and value assumption, not a documented guarantee. |
| `libshmem_device.signal_op`, `NVSHMEM_SIGNAL_ADD` or `NVSHMEM_SIGNAL_SET` | [`Shmem.signalOpTerm` (167–172), `Shmem.Call.lower` (134–154)](../../VeriTile/Dist/Frontend/TritonDist/Shmem.lean): pattern-b signal bump with shmem release mode. ADD computes `old + amount`; SET replaces the word. | NVSHMEM 3.6.5 NV-SIG (E-NV10, E-NV12), TD-SH and TD-SHC at `7908e4e`. |
| `libshmem_device.putmem_signal_block`, `putmem_signal_nbi_block`, `putmem_signal_nbi_warp` | [`Shmem.lowerCopy` (103–130)](../../VeriTile/Dist/Frontend/TritonDist/Shmem.lean) retains the signal bump in the transfer completion. ADD/SET use the same counter operations. The transfer payload accesses remain plain reads/stores; the signal is not an RMW of the payload. | NVSHMEM 3.6.5 NV-SIG (E-NV8, E-NV9, E-NV12, E-NV16), TD-API/TD-PRIM at `7908e4e`. |

The signed S2 `SignalOp.apply`, `SignalOp.kind`, `Bump.accesses` and
`Event.accesses` in [`Event.lean`](../../VeriTile/Dist/Event.lean) distinguish
the ADD counter's memory update from SET's store. The internal delivery,
phase and rendezvous counter increments in `Shmem.lean` and
`LanguageExtra.lean` have no memory-word access. They are not additional
source atomic primitives. Base Triton `tl.load`, arithmetic and `tl.store`
lower to distinct core statements, and a scoped load, independent compute
and scoped store lower to separate access plans, not one RMW. The base
frontend lowers add, exchange and CAS as listed above. Only the five other
documented base atomics (`tl.atomic_max`, `tl.atomic_min`, `tl.atomic_and`,
`tl.atomic_or`, `tl.atomic_xor`; TR-CORE at `v3.5.1`,
[lines 2355–2407](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/language/core.py#L2355-L2407))
are rejected at algorithm projection: `unsupportedAtomic2` emits an effect
marker and `ComputeKernel.toAlgorithm?` reports `requiresEffectProjection`
with the offending name. The five named rejections are gated in
`AtomicUpdateBoundary.lean`; exchange and CAS are not in that rejected set.
Their distributed-composition-path restriction is separate (#696). Both
base and distributed source-to-S3 projection obligations belong to #82.
The TileLang DSL's
`Statement.update` denotes an augmented assignment in its syntax, not an
S2 atomic event or S3 memory payload; its current core lowerer does not
provide an atomic event bridge.

**Element dtype (#766).** For `language_extra` `atomic_add` and
scoped `tl.atomic_add`, the S3 add is at the pointer's element dtype: the
composed elaborator records that dtype at each atomic add site, and
`castAddend` casts the operand to it before `AtomicOp.ofCell` builds the
operation (E-TR2). A bare integer literal operand is `int` first, as
`to_tensor` types it (E-TR3). The casts are those of `evalOp`; a float operand
of an integer element has no cast and the atomic has no projection, as
`evalOp` has none for `floatToInt`/`floatToNat`. A negative `int` operand of a
`nat` element has no projection either, rather than `castIntToNat`'s clamp to
0 (#791). For `language_extra` `atomic_add`, non-integer pointer elements (such as `real` and float dtypes) have no projection, matching E-TD19's integer-element assertion (#793); scoped `tl.atomic_add` still casts to float and `real` elements. This **deviates** from
upstream `Stmt.atomicAdd`, which adds at the operand's dtype. The two agree
when the operand already has the element dtype:
`AtomicOp.atElement_self` proves that the operation is then `AtomicOp.ofCell`
of the operand, the add at the operand's dtype whose `apply` is one lane of
upstream `stepStmt` (`AtomicOp.apply_add`). Base `tl.atomic_add` is
unchanged. In [`TritonDistAtomicBridge.lean`](../../tests/lean/dist/TritonDistAtomicBridge.lean)
the literal spelling of T08 writes a `nat` cell, and K19's second CTA
projects on it (`k19SecondCta`).

The [source-to-S2 regressions](../../tests/lean/dist/AtomicUpdateBoundary.lean)
quantify over the evaluator-supplied old values, operands and addition;
they check active and inactive lanes, both CAS outcomes, the separate
load/store path and the counter mappings. They validate the executable
translation under the readings above, not the arithmetic implementation or
hardware behaviour of the pinned primitives, and they construct no S3
payload. The signed type remains in
[`SegmentSpec.lean`](../../VeriTile/Staging/Dist/SegmentSpec.lean). Since
#696 (PR #754) the S3 bridge
[`TritonDistProgram.lean`](../../VeriTile/Staging/Dist/TritonDistProgram.lean)
produces `AccessValue.update` payloads, only through `AtomicOp.toValue`;
`agentProgram_update_documented` and `projectFlat_update_documented` prove
this for every emission, and `TritonDistAtomicBridge.lean` holds the per-form
regressions. N5′ is narrowed by #82 (S3) to its registry sentence (Statement SHA-256 `d5840a07a14010524af259004c35ace4b54044d5d1311e3fcce68f1363a25b40`, computed on the UTF-8 blockquote lines with no trailing LF, pinned by `scripts/check_registry_affected_kernels.py`):

> S3.1 N5′, narrowed by #82 (S3: #696, PR #754). The front end proves that
> every `AccessValue.update` payload is `AtomicOp.toValue op` with `op` in the
> closed `AtomicOp` table, and that `AtomicOp.apply` agrees with the upstream
> `stepStmt` atomic add on one lane. What remains trusted is a reading of the
> pinned sources: (1) the `AtomicOp` table and `AtomicOp.apply` match the
> pinned documentation of each source atomic they model (TR-CORE `v3.5.1`
> E-TR1 for `tl.atomic_add`, whose operand is first cast to the pointer's
> element type as `semantic.py` line 1329 casts it, E-TR2; TD-API/TD-LEC at
> `7908e4e` for `language_extra` `atomic_add`, with the old-value return under
> A1(b)); and (2) the front end attaches the `SiteEvent.atomic` tag only to
> those documented atomic forms, which holds by construction and per-form
> regression tests, not by a theorem. A plain load, computation and store
> never becomes one atomic event.

### A13 `triton_cta_single_barrier_participant`

| Field | Value |
| --- | --- |
| Name | `triton_cta_single_barrier_participant` |
| Class | semantic source |
| Status | Registered under [the user's list-t decision Q8(a) on #695](https://github.com/VeriInfra-Lab/VeriTile-2/issues/695). Statement SHA-256 `40fb177080c477e6141f4d09c712c61a4d70d7b334c9d47577e677e44fa9ebef` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | When the whole CTA is one agent, the CTA is the single participant of `Counter.phase c 0` for `__syncthreads`. Races between threads inside the CTA are not visible at this granularity. A CTA with thread programs cannot also use this CTA-level barrier. |
| Source or rationale | [TritonDistSubset.md](TritonDistSubset.md), M2, interpreted at whole-CTA granularity by Q8(a). |
| Affected kernels | K1, Triton-distributed Tutorial 01. D4 `reduce_topk_reduce_scatter_ring_intra_node_kernel`, the ring consumer of the fixed file only: each ring consumer CTA is one agent, and the `__syncthreads()` of `ringReceive` is its single-participant barrier (`RingConsumerSound.roster`; owner decision 2026-12-13, list 13, item 2). K21 repaired ring launch `repairedRingLaunch` (our own newly written single-CTA fused ring, not the upstream form; #1859): each ring CTA is one agent (`wholeCta := true`), and the two `__syncthreads()` rounds of `compiledRingBody` are its single-participant barriers (`K21RepairedRingLaunch.ringRoster`; owner list 43 item 10). K3 and K4, Triton-distributed Tutorial 03, and D3 `all_to_all_v_2d_inter_node_kernel` for the CTA and block or warp calls covered by the enabled readings. |
| Beyond documentation | The single participant represents the CTA as a whole. The projection carries no information about races between its threads. |
| Event interface | The CTA emits a phase-counter increment of one at CTA release, then waits with CTA acquire for the current phase on `Counter.phase c 0`. |

The Tutorial 01 producer and consumer source-to-event correspondence theorem
required by [K-T01.1 (#148)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/148)
must take A13 when it identifies their CTA barriers with the K1 events. The
fixed-variant correctness proof in [K-T01.2 (#149)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/149)
can then use that correspondence. The K1 event model starts at whole-CTA
granularity.

The barrier at [`allgather_group_gemm.py:126`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allgather_group_gemm.py#L119-L128)
separates per-lane atomic adds from a subsequent load. Its source
correspondence in [#189](https://github.com/VeriInfra-Lab/VeriTile-2/issues/189)
must establish that the whole-CTA view is appropriate for that proof before
the kernel is listed here.

**Claim boundary (DL-15, [#272](https://github.com/VeriInfra-Lab/VeriTile-2/issues/272)).** In line with the project's CTA-granularity schedule claim (owner list 39 decision 4), theorems and models formulated at whole-CTA or collective-block/warp agent granularity under A13 (K1 and the D4 ring consumer) and decision D4 cover interleavings and race freedom only between the modeled agents and do not verify interleavings finer than CTA granularity, uniform thread participation, or the absence of intra-CTA or intra-warp races.

### A14 `simt_region_handoff`

Signed by the user on 2026-12-01 and recorded on [#840](https://github.com/VeriInfra-Lab/VeriTile-2/issues/840). Main Statement SHA-256 `9da4d15f1531cbf389636bc44cfa4f4a9539243b8dff14be3401614216749f61` (pinned by `scripts/check_registry_affected_kernels.py`; subclauses pinned below by `scripts/check_a14_lane_source_text.py`).

**A14 `simt_region_handoff`** (semantic source, with compiler evidence). In a CTA kernel at Triton-distributed `7908e4ea`, when one CTA's source path reaches a `dl.simt_exec_region`: every thread of that CTA starts the region after all of the CTA's preceding work, and the CTA's following work starts after every thread has finished the region, including the barrier the compiler generates at the region's end.

**Implicit regions.** A branch on `tid(0)` that more than one thread may take is read as a region under this assumption only if both of these hold, both checked by the front end:
1. on the same path before the branch, the CTA issued no event and performed no memory access, unless a `__syncthreads` separates that event or access from the branch;
2. the region extends from the branch through the next `__syncthreads` on the same path; that barrier exists, and between the end of the branch and that barrier the CTA issues no event and performs no memory access.

A memory access is a load, store or atomic through a pointer; statements that only bind scalars are allowed. If either condition fails, the front end reports a pinned diagnostic and produces no projection. For an implicit region, the exit handoff below represents the source `__syncthreads` of condition 2. The entry handoff represents the separating `__syncthreads` of condition 1, or orders nothing when the CTA issued no earlier event and performed no earlier memory access.

**Event interface.** Each CTA has two model-private words, entry and exit. They are initially zero, and disjoint from every source cell and from every other bookkeeping word.
- At the k-th region entry, the CTA program adds one to the entry word with GPU release.
- Each of the CTA's `n` launched threads waits for `≥ k` with GPU acquire before its first region event.
- After its last region event, each thread adds one to the exit word with GPU release.
- The CTA waits for `≥ k · n` with GPU acquire before its continuation.

The event interface models the two generated barriers of an explicit region, and the source barriers of an implicit region described above, as the entry and exit handoffs. No source operation and no output observation reads or writes the words. The assumption orders nothing between CTAs or ranks. Inside the region, threads are ordered only by source operations (`__syncthreads`, A3 spins). It does not establish race freedom, progress or termination.

**Beyond documentation.** The `simt_exec_region` docstring calls it a "SIMT (per-thread) execution region" ([`simt_ops.py:257-266`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/simt_ops.py#L257-L266)) and states no ordering against the surrounding block code. Compiler evidence:
- the region lowering emits a barrier at the start of the region body ([`simt_ops.py:417`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/simt_ops.py#L417)) and another before the region's yield ([`simt_ops.py:425`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/simt_ops.py#L425));
- `__syncthreads`, imported by K3 and K4 from `triton_dist.language.extra.language_extra` (`T03:44`), is a dispatch stub there ([`language/extra/language_extra.py:62-64`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/extra/language_extra.py#L62-L64)); on CUDA it is `create_barrier()` ([`language/extra/cuda/language_extra.py:108-110`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/extra/cuda/language_extra.py#L108-L110)), the same IR barrier;
- the region binds its block size from `ext.distributed_get_block_size` ([`simt_ops.py:377`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/simt_ops.py#L377)).

**Not checked:** that the IR barrier survives the later lowering passes as a CTA-wide barrier; and that the launched block size, and hence `n`, equals `num_threads = num_warps × threads_per_warp` ([`language_extra.py:110`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/extra/language_extra.py#L110)), which is an inference about Triton's launch.

**Lane-source call clause.** Signed by the user on 2026-12-06 and recorded on [#183](https://github.com/VeriInfra-Lab/VeriTile-2/issues/183#issuecomment-7458805334). Signing text: "2026-12-06, A14 lane-source calls (ck(b), #1097, clause sha256 01b2f040…), approved by the user (decision lists ck, cm, cr, cw), on the conditions recorded there." The clause below is quoted byte for byte from [#1097](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1097#issuecomment-7438974766); `scripts/check_a14_lane_source_text.py` checks that it hashes to the signed SHA-256 `01b2f04077af88451bc0dee043da843fcd6a0c7cd7b807be05feb56720b3f212`.

**Lane-source calls (reading of the implicit-region clause, decision ck(b)).** A call, on a CTA source path, of a pasted `@triton.jit` helper that the front end binds as a lane source is read as an implicit region under this assumption if all of the following hold, all checked by the front end. Each thread of the CTA executes the helper body; the body contains no `dl.simt_exec_region` and no CTA-only operation, and its `__syncthreads` are reached under uniform control.

1. **Entry.** On the same path before the call, the CTA issued no event and performed no memory access, unless a `__syncthreads` separates that event or access from the call (condition 1). The work of threads inside an explicit `dl.simt_exec_region` is not counted: it is already ordered by A14's explicit exit. Work that the CTA itself performs before or after such a region is counted as usual. The entry and exit words of A14's event interface are not events for this item. Statements that item 3 defines as doing no work count as scalar bindings.
2. **Adjacent exit.** On every path from the return of the call, the next CTA operation that is not a scalar binding is either a `__syncthreads`, called the closing barrier, or a call of `common_ops.barrier_on_this_grid`. The path may leave enclosing branches and may enter a branch arm, but only if every branch condition on the way is launch-determined: program id, number of programs, rank, number of ranks, or a constexpr. When the next operation is `barrier_on_this_grid`, the reading applies only in a kernel launched as a cooperative grid, which is then a hypothesis of the theorem as A9 requires. The call's exit handoff is placed before the CTA's arrival at that barrier, and A9's statement orders every access before the barrier before every access after it. The barrier keeps its own A9 events.
3. **Nothing between.** Between the return of the call and the closing barrier, or the arrival at `barrier_on_this_grid`, the CTA issues no event and performs no memory access. With profiling disabled, `profiler.record` is the identity and `Profiler.create` constructs disabled profiler state; neither does any work.
4. **Uniform control.** The call, every closing barrier and every `barrier_on_this_grid` of item 2 are reached under launch-determined control. None of them lies in a loop whose trip count is not launch-determined.

For such a call, the exit handoff represents the closing `__syncthreads` of item 2, or comes before the arrival at `barrier_on_this_grid`. The entry handoff represents the separating `__syncthreads` of item 1, or orders nothing when the CTA issued no counted earlier event or memory access. A closing barrier closes only the call before it; like any `__syncthreads`, it still separates earlier work from a later call under item 1. Every other CTA `__syncthreads` on a path that has a SIMT region remains refused (A13).

**A13 readings for lane-source paths.** Signed by the user on 2026-12-12 (decision list 7) and recorded on [#1476](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1476#issuecomment-7652026768). Signing text: “#1476 条款：[读法 1、读法 2 都签；范围 (B)；批准"不属于本条款"一段的新写法；接受 D3 的启动前提 nnodes ≥ 1]。#1505 照此合并。” The owner chose scope (B) for reading 2 (every Triton-distributed kernel, with exactly the shape below) and approved the paragraph “Not part of the clause” below with the same signature; the D3 launch premise `nnodes ≥ 1` is a separate decision and not part of the clause. The clause below is quoted byte for byte from the text presented for signature (#1505, also recorded in that #1476 comment); `scripts/check_a14_lane_source_text.py` checks that it hashes to the signed SHA-256 `faa817200b242b02975f9e2a8e9a94efe61f2c743288081758ec3ae4d9d5d05d`.

**A13 readings for lane-source paths (decision #1476 Q1 (b)).** These two readings add two exceptions to the last sentence of the signed lane-source call clause ("Every other CTA `__syncthreads` on a path that has a SIMT region remains refused (A13)."); that signed text and its hash are unchanged. Both readings are checked by the front end from the source syntax alone.

1. **Barrier with nothing since the previous barrier.** On a source path checked by the lane-source call adapter, a CTA `__syncthreads` that is reached under launch-determined control does no work if, on the same path since the previous CTA `__syncthreads`, the CTA issued no event and performed no memory access. The previous barrier may be a consumed closing barrier, the closing barrier of reading 2, or a barrier dropped under this reading. The front end emits nothing for such a barrier, including no A13 event. The following do not count as work: scalar bindings (including the offset aliases of #1476 Q3 (a)), the evaluation of launch-determined branch conditions and loop headers, and the statements that item 3 of the lane-source call clause defines as doing no work. In a loop, the path continues from the end of one iteration to the start of the next. Not covered: a barrier at the start of the kernel; a barrier with a call of `barrier_on_this_grid`, an NVSHMEM call, any other call, or a SIMT region (explicit, implicit or lane-source) between it and the previous barrier; and a barrier after any other work. Reverse controls (refused): a load between the two barriers; a store on one launch-determined branch arm between the two barriers.

2. **Thread-0 wait closed by a barrier.** Consider a statement `if t == 0:` that meets all of the following, checked syntactically:
   - `t` is a name bound by `tid(0)` and not rebound since;
   - the condition compares `t` with the literal `0`, and there is no `else` arm;
   - the body consists only of `while ld_acquire(…) <comparison> …: pass` loops, with a pointer and bound that read no memory;
   - the body reads neither `t` nor any name derived from `tid` or bound inside a SIMT region;
   - the statement is immediately followed by `__syncthreads()`, with no statement between;
   - the statement is reached under launch-determined control, and the implicit-region reading (A14) does not apply.

   Such a statement is read as a wait performed by the CTA in its program order, followed by its closing barrier. The barrier is consumed as that closing barrier and is not an ordinary barrier for A13. Assumption beyond the source: the CTA's work before the branch is ordered before thread 0's acquire loads, although the source has no barrier there; the barrier orders the wait before every later operation of every thread of the CTA, which the source does state. Not covered: a binding, store, atomic, release, NVSHMEM call, block (tensor) operation, call, `__syncthreads` or SIMT region in the body; a statement between the branch and the barrier; an `else` arm; any other condition on `t`. Reverse controls (refused): a statement between the branch and the barrier; a barrier inside the branch; an `else` arm; a scalar binding in the body (with the lane-source adapter and without it); a wait that reads a lane alias other than `t` (with the adapter and without it); a condition on a name derived from `t` (for example `u = t + 1`; with the adapter and without it); a block store in the body; a release store in the body (without the adapter); the reduce_scatter shape (a CTA store followed by `if t == 0:` with a release store and a barrier, `tests/lean/dist/TritonDistRegions.lean`).

   **Scope of reading 2 (owner's choice).** Option B (implemented): reading 2 applies in every Triton-distributed kernel, with exactly the shape above. Option A: only on source text produced by the lane-source call adapter; this needs a marker that only the adapter can set, plus a gate check that the marker appears only in the adapter, which is a follow-up and not implemented.

Every other CTA `__syncthreads` on a path that has a SIMT region remains refused (A13).

**A13 reading 3 for lane-source paths.** Signed by the owner on 2026-12-15 (owner list 34), recorded on [#1534](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1534#issuecomment-7719897484). The text below is quoted byte for byte from the text presented for signature on [#1476](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1476) (D3, [#1534](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1534)). The front end implements it only in declarations that enable it with its front-end option (`CheckedLaneScope.lean`); the Coverage check allows that option only on the repaired D3 quotation and on the reading's tests. `scripts/check_a14_lane_source_text.py` checks that it hashes to the signed SHA-256 `f00f87fd3ff31d1ac6f3b50457ebb32a10704e05e2a81514f6d716b1fb80ac6b`. Sources for its assumption: E-NV2 and E-NV28 (a `quiet` orders only the calling thread's operations), E-NV30 (ordering between threads and a `quiet` is the program's responsibility) and E-NV31.

**A13 reading 3 for lane-source paths (decision #1476, D3 refusals 1 and 4).** This reading adds a third exception to the last sentence of the signed lane-source call clause ("Every other CTA `__syncthreads` on a path that has a SIMT region remains refused (A13)."). It also extends to a CTA with thread programs the front end's treatment of an elected thread-0 signal, which the front end otherwise applies only when the whole CTA is one agent (A13). The lane-source call clause, readings 1 and 2, and their hashes are unchanged. The reading is checked by the front end from the source syntax alone.

**Coverage.** The reading covers only code that the repaired D3 source (`all_to_all_vdev_2d_offset_inter_node_fixed.py`) adds to the pinned upstream source: the zeroing branch of repair C8 with the `quiet` and the `__syncthreads` that follow it, under entry (b), and the forwarding signal of repair C11 with the barrier before it and the `quiet` of repair C5 after it, under entry (a). The front end applies the reading only in a declaration that enables it with a front-end option, and a gate check allows that option only on the repaired D3 quotation and on the front-end tests of this reading's target shapes and reverse controls. No upstream statement is read under this reading. Upstream statements on those paths are constrained only by its entry and exit conditions, and the assumption below orders the new signals before new code only.

3. **Elected thread-0 signals on a lane-source path.** On a CTA source path checked by the lane-source call adapter, consider a statement `if t == 0:` that meets all of the following, checked syntactically:
   - `t` is a name bound by `tid(0)` and not rebound since;
   - the condition compares `t` with the literal `0`, and there is no `else` arm;
   - the body consists only of `libshmem_device.signal_op(…)` calls and of `for i in range(…)` loops whose bodies again consist only of such calls and loops;
   - the operation argument of each `signal_op` is `NVSHMEM_SIGNAL_SET`. Every other argument and every loop header is a scalar expression built from literals, constexprs, program id, number of programs, rank, number of ranks, pointer parameters, names bound only to such expressions and only under launch-determined control, and the indices of the enclosing loops in the body. None of them reads memory, `t`, any other name derived from `tid`, or any name bound inside a SIMT region;
   - the statement is reached under launch-determined control, outside every SIMT region, and not between a lane-source call and its closing barrier;
   - **entry:** either (a) the statement immediately follows, in the same statement list, a CTA `__syncthreads()` reached under launch-determined control, with no statement between, that is not the closing barrier of a lane-source call or of reading 2, called its opening barrier; or (b) on the same path from the start of the kernel to the statement, the CTA executed only statements that do not count as work;
   - **exit, under both entries:** the statement is followed immediately by a CTA `libshmem_device.quiet()`, and that `quiet` is followed immediately by a CTA `__syncthreads()` or by a call of `barrier_on_this_grid` under the conditions of item 2 of the lane-source call clause, called its exit barrier. "Followed immediately" is taken on the path: the next statement is the next statement of the same statement list or, when the statement is the last statement of an arm of one or more enclosing `if` statements, the first statement after the outermost `if` whose arm it ends; leaving a loop body does not count. For example, a branch that is the last statement of the arm of `if pid == 0:` is followed immediately by a `quiet` that is the first statement after that `if`. Allowed between the end of the statement and the exit barrier: that one `quiet`, and nothing else.

   For entry (b), only the following do not count as work: scalar bindings, that is, bindings of an expression built from literals, constexprs (including `tl.constexpr(…)` of a pointer's element width), program id, number of programs, rank, number of ranks, pointer parameters, names already bound to such expressions, arithmetic and comparisons, `tl.cast` of such an expression, and `x if c else y` where `x` and `y` are such expressions and `c` is a constexpr (this includes pointer aliases and the offset aliases of #1476 Q3 (a)); bindings of `tid(0)` and of names derived from it; the evaluation of launch-determined branch conditions and loop headers; and the statements that item 3 of the lane-source call clause defines as doing no work. Every other statement counts as work, including a binding of a block value such as `tl.arange(…)`. In a loop, the path continues from the end of one iteration to the start of the next.

   Such a statement is read as thread 0's signal operations, issued by the CTA in its program order, as on a CTA path without a SIMT region. Under entry (a) the opening barrier is consumed: it is not an ordinary barrier for A13, and the front end emits nothing for it, including no A13 event. An exit barrier that is a CTA `__syncthreads` is consumed in the same way only if the statement, its `quiet` and that barrier are consecutive statements of one statement list; like any `__syncthreads`, a consumed exit barrier still separates earlier work from a later call under item 1 of the lane-source call clause. A CTA `__syncthreads` that follows the `quiet` after leaving an enclosing `if`, which other paths reach without the statement, is not an exit barrier. An exit through `barrier_on_this_grid` keeps its A9 events. A barrier consumed by reading 3 still counts as the CTA `__syncthreads` that follows reading 4's first `quiet` and ends its window.

   Assumption beyond the source, under both entries: thread 0's signals precede, in the CTA's program order, the `quiet` that the exit condition places immediately after the statement, although the other threads may call that `quiet` first and the source has no barrier between. The source states the rest: under entry (a) the opening barrier orders every earlier operation of every thread of the CTA before the signals, and under entry (b) the CTA did no work before them; thread 0's own `quiet` follows its signals in its program order, and the exit barrier orders that `quiet` before every later operation of every thread of the CTA. In the repaired D3 source that `quiet` is the one of repair C8 under entry (b), and the one of repair C5, before the grid barrier, under entry (a).

   Not covered: an operation other than `NVSHMEM_SIGNAL_SET`; a load, store, atomic, acquire, release, wait, binding, call, block (tensor) operation, NVSHMEM call other than `signal_op`, `__syncthreads` or SIMT region in the body; an argument or loop header that reads memory or a lane alias; a statement between the opening barrier and the branch; an `else` arm; any other condition on `t`; a branch inside a SIMT region or between a lane-source call and its closing barrier; a branch after any statement that counts as work, including a `tl.arange` binding, without an opening barrier; a branch in the body; an opening barrier that closes a lane-source call or reading 2; under either entry, any statement between the branch and its `quiet` or between that `quiet` and the exit barrier, including a binding, a branch, a procedure call, a load or store, an atomic, acquire or release access, a wait, a `fence`, a `membar` or another NVSHMEM call; a branch whose next statement on the path is not a `quiet`, including a branch that ends a loop body; a `quiet` not followed immediately by an exit barrier; a CTA `__syncthreads` reached after leaving an enclosing `if` as the barrier after the `quiet`; any code outside the coverage above. Reverse controls (refused): a statement between the opening barrier and the branch; a load in the body; a release store in the body; a `quiet` in the body; a `signal_wait_until` in the body; a `signal_op` with `NVSHMEM_SIGNAL_ADD` in the body; a barrier inside the branch; an `else` arm; a pointer argument that reads `t`; a peer argument derived from `t`; a condition on a name derived from `t`; the condition `t == 1`; a loop header that reads memory; a loop header that reads `t`; the branch under a data-dependent condition; the branch between a lane-source call and its closing barrier; a CTA load before the branch with no opening barrier; a `tl.arange` binding before the branch with no opening barrier; a launch-determined `if` inside the body; a `fence` in the body; a `putmem_signal_nbi` in the body; the branch in a launch-determined loop whose next iteration reaches it after CTA work without an opening barrier; an opening barrier that is the closing barrier of a lane-source call; under either entry: CTA work after the branch and then a `quiet` and a barrier; a CTA store through the signalled pointer parameter, or through an alias of it (for example `h = g + 1`), between the branch and its `quiet`; a CTA store through another pointer parameter between the branch and its `quiet`; a release store, a `signal_op` or a `signal_wait_until` on another pointer parameter between the branch and its `quiet`; a procedure call between the branch and its `quiet` that is passed a pointer derived from the signalled pointer parameter (for example `g + 1`); a data-dependent branch between the branch and its `quiet`; an ordinary store by thread 0 (`if t == 0:` with `st`) between the `quiet` and the exit barrier; a scalar binding after the branch inside the enclosing `if` arm, before the `quiet` that follows that `if`; a `quiet` followed by CTA work before the barrier; a region after the `quiet` with no barrier between; an exit through `barrier_on_this_grid` with a false flag; a branch that ends the arm of `if pid == 0:`, followed after that `if` by a `quiet` and a CTA `__syncthreads`, then a lane-source call; under entry (b), the exit `__syncthreads`, then a CTA store, then a lane-source call with no barrier between the store and the call; the target shape in a declaration that does not enable the reading.

Every other CTA `__syncthreads` on a path that has a SIMT region remains refused (A13).

**A13 reading (b′) for lane-source paths.** Signed by the owner on 2026-12-14 (owner list 29 item 1), recorded on [#1534](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1534#issuecomment-7696456517), with deviation C16 accepted. The text below is quoted byte for byte from the text presented on [#1534](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1534) (D3 inventory row 5, option (b′), with repair C16; owner list 24, 2026-12-14: probe as a deviation). The front end implements it only in declarations that enable it with its front-end option (`CheckedLaneScope.lean`); the Coverage check allows that option only on the repaired D3 quotation and on the reading's tests. `scripts/check_a14_lane_source_text.py` checks that it hashes to the signed SHA-256 `8c81a36c1f06ec5a3f85e62990fb6f57e32fd1d946da54cc7db03ea8cf3ef40c`. The phrase "which this reading takes A14's implicit-region clause to cover" is a reading of signed A14, not a clarification: read literally, A14's "more than one thread may take" excludes `if t == 0:`, which only thread 0 takes, while the front end already reads such a branch as an implicit region (D3's refusal before C16 is A14 condition 2's message).

**A13 reading (b′) for lane-source paths (D3 inventory row 5, repair C16).** This reading adds a fourth exception to the last sentence of the signed lane-source call clause ("Every other CTA `__syncthreads` on a path that has a SIMT region remains refused (A13)."), which is repeated after readings 1 and 2 and after reading 3. The lane-source call clause, readings 1 to 3 and their hashes are unchanged. The reading is checked by the front end from the source syntax alone.

**Coverage.** The reading covers only the CTA `__syncthreads` that repair C16 adds to the repaired D3 source (`all_to_all_vdev_2d_offset_inter_node_fixed.py`), immediately after thread 0's token-count branch, whose body loads the two token counts with acquire loads, casts them and stores them with release stores to `send_recv_num_tokens`. The front end applies the reading only in a declaration that enables it with a front-end option, and a gate check allows that option only on the repaired D3 quotation and on the front-end tests of this reading's target shapes and reverse controls. No upstream statement is read under this reading.

**Implicit-region closer (b′).** On a CTA source path checked by the lane-source call adapter on which a SIMT region was reached before, a statement `if t == 0:` (`t` bound by `tid(0)` and not rebound since; no `else` arm; a branch on `tid(0)` that every thread evaluates and only thread 0 takes, which this reading takes A14's implicit-region clause to cover), which A14 reads as an implicit region (conditions 1 and 2, checked by the front end), and which is followed immediately in the same statement list by `__syncthreads()`, has that barrier as the region's closing barrier (A14 condition 2); it is not a barrier A13 refuses. It is not a previous barrier for reading 1, not an opening barrier for reading 3, and not the separating barrier of a following lane-source call or explicit region. [Scope: the repaired D3 quotation only (option).]

"Followed immediately in the same statement list" means that the barrier is the next statement of the list that holds the branch, with no statement between; a barrier reached after leaving an enclosing `if` whose arm the branch ends is not covered. The region's body, entry and exit are those of A14's implicit-region reading and are checked by the region front end as for any implicit region; this reading adds no assumption beyond A14. The barrier orders thread 0's loads and stores before every later operation of every thread of the CTA, which the source states.

Not covered: a statement between the branch and the barrier, including a binding or CTA work; a barrier after leaving an enclosing `if`; an `else` arm; any other condition on `t`, including `t == 1`, `t < 32` or a condition on a name derived from `t`; a `__syncthreads`, SIMT region, lane-source call or grid barrier in the body; a branch after CTA work since the last barrier; a branch on a path with no SIMT region before it; a branch between a lane-source call and its closing barrier; a body that A14's implicit-region reading refuses; a grid barrier after the branch; any code outside the coverage above. Reverse controls (refused): CTA work between the call's closing barrier and the branch; CTA work between the branch and the barrier; a branch that ends the arm of `if pid == 0:`, with the barrier after that `if`; a second `__syncthreads` right after the closer, then CTA work; the closer followed immediately by a lane-source call; the shape on a path with no SIMT region before it, then a lane-source call; the closer as the opening barrier of reading 3; the target shape in a declaration that does not enable the reading.

Every other CTA `__syncthreads` on a path that has a SIMT region remains refused (A13).
**A13 reading 4 for lane-source paths.** Signed by the owner on 2026-12-15 (owner list 34), recorded on [#1534](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1534#issuecomment-7719897484), together with the metadata text of its second assumption. The text below is quoted byte for byte from the text presented for signature on [#1476](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1476) (D3, [#1534](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1534)). The front end implements it only in declarations that enable it with its front-end option (`CheckedLaneScope.lean`); the Coverage check allows that option only on the repaired D3 quotation and on the reading's tests. `scripts/check_a14_lane_source_text.py` checks that it hashes to the signed SHA-256 `134fba6c482e56870b3febf4b659ee9cf9e551aa1522bb3f18491001f4f56850`. Its second assumption is the named trust assumption `warp_quiet_completes_warp_calls` (`VeriTile/Dist/Assumptions.lean`); its signed metadata text hashes to SHA-256 `11e735e6cd41fc79499898b16927153dc86130e72ced1d0d7010c8d652e1aab7` and `tests/lean/dist/TrustAssumptions.lean` pins it. For D3, cover condition (iii) is P10 (launch premise of the D3 Result; accepted by the owner on 2026-12-15, owner list 34, as a named launch premise; not proved, and no tool checks it): cover condition (iii) of this reading, that is, every access through a source parameter of the exit condition, or through a pointer derived from it, stays within that parameter's own range, and no access through any other pointer parameter reaches that range. The D3 Result takes it as a premise of its own; the launch premise on the host segments does not imply it. That premise (sign-package premise P9, not signed; the cover condition below calls it "(P9)") states that the five metadata pointer arguments `in_splits_offsets`, `trans_in_splits_offsets`, `recv_splits_offsets`, `out_splits_offsets` and `per_node_offsets` address pairwise disjoint ranges of one symmetric buffer `split_meta_buf`, and that every access the kernel makes through one of these arguments, or through a pointer derived from it, stays within that argument's own range.

**Reading 4 for lane-source paths: warp-strided puts (decision #1476, D3 decision page §5 item 2).** This reading lets the front end attribute to the CTA the warp-scope put-with-signal calls of a warp-strided loop on a CTA source path that has a SIMT region. The lane-source call clause, readings 1 to 3, and their hashes are unchanged. The reading is checked by the front end from the source syntax alone, except the cover condition below, which the reading does not establish.

**Coverage.** The reading covers only the warp-strided metadata exchange of the D3 source, which no repair changes. The front end applies it only in a declaration that enables it with a front-end option, and a gate check allows that option only on the repaired D3 quotation and on the front-end tests of this reading's target shapes and reverse controls.

4. **Warp-strided warp-scope puts.** On a CTA source path checked by the lane-source call adapter, consider a statement `for v in range(w, n, num_warps):` that meets all of the following, checked syntactically:
   - `t` is a name bound by `tid(0)`, `w` is a name bound by `t // 32`, and neither is rebound since;
   - the step is the constexpr parameter `num_warps`, which the kernel does not write. The bound `n` is a scalar expression built from literals, constexprs, program id, number of programs, rank, number of ranks, and names bound only to such expressions and only under launch-determined control. It reads no memory, no name derived from `tid` and no name bound inside a SIMT region;
   - the body consists only of `libshmem_device.putmem_signal_nbi_warp(…)` calls;
   - in each call the signal operation is `NVSHMEM_SIGNAL_ADD` and the target PE argument is `v`. Every other argument is a scalar expression of the kind allowed for `n`, which may also use pointer parameters, names bound only to pointer aliases (a pointer parameter or such a name, either possibly plus such an expression, or `x if c else y` between such names with a constexpr `c`), names bound by `tl.constexpr(p.dtype.element_ty.primitive_bitwidth) // k` with `p` a pointer parameter under its own binding and `k` a scalar expression of the kind allowed for `n` (the element width of `p`, fixed for the launch), and `v`. No argument reads memory, `t`, `w` or any other name derived from `tid` except `v`, or any name bound inside a SIMT region;
   - pointer roots and aliases are taken from the binding in force at each point: from a rebinding on, a name, including the name of a pointer parameter, has the root of its new binding, and a name bound to it before the rebinding keeps the root it had then;
   - the statement is reached under launch-determined control, outside every SIMT region, and not between a lane-source call and its closing barrier;
   - **entry:** on every path to the statement, the last CTA operation other than a scalar binding, a statement that item 3 of the lane-source call clause defines as doing no work, a `membar`, and the evaluation of a launch-determined branch condition is a CTA `__syncthreads`, or a call of `barrier_on_this_grid` whose cooperative flag is `true` once constexprs are specialized (a cooperative grid, A9, under the conditions of item 2 of the lane-source call clause);
   - **exit:** on every path from the end of the statement up to the next CTA `__syncthreads` or cooperative call of `barrier_on_this_grid` (cooperative as in the entry condition; a call that is not cooperative does not end the window), neither the CTA nor a thread of a SIMT region performs a `quiet`, `fence` or `membar` (also spelled `__fence`), or a store, an atomic (including every `tl.atomic_` call), an NVSHMEM call or a procedure call through a pointer derived from a pointer parameter that the source argument of a call in the body is derived from; a procedure call (an explicit SIMT region or a bound procedure) counts if any name it mentions is so derived. On every path from the end of the statement, the CTA calls `quiet` before any NVSHMEM barrier or sync call by the CTA or a thread (such as `barrier_all_block`), and the first `quiet` after the statement, by the CTA or by a thread, is a CTA `quiet` immediately followed by a CTA `__syncthreads` (in the repaired D3 source, the `quiet` and the `__syncthreads()` that repair C11 adds before the forwarding signals). A barrier consumed by reading 3 still counts as the CTA `__syncthreads` that follows that first `quiet`.

   **Cover condition (not part of this reading).** The reading is used only where all of the following hold for the launch. (i) A tool check has established that the kernel declares a constexpr parameter named exactly `num_warps` and that the launch passes `num_warps=32` once; for the warp count, this is all that the tool check pins. (ii) The CTA has exactly `num_warps` warps of 32 threads. Item (ii) is the behaviour of the Triton launcher, which A14 lists as not checked (the launched block size); no tool check establishes it, and the use of this reading rests on it as an assumption. (iii) Every access through a source parameter of the exit condition (a pointer parameter from which the source argument of a call in the body is derived), or through a pointer derived from it, stays within that parameter's own range, and no access through any other pointer parameter, or through a pointer derived from one, reaches that range. The reading tells pointers apart only by the pointer parameter they are derived from, so it relies on (iii); the front end sees parameter names only and does not check it. Other pointer parameters may overlap each other. For D3, (iii) is a launch premise of the D3 Result in its own right; the launch premise on the host segments (P9) does not imply it. Given (i) and (ii), `w` takes each value `0, …, num_warps − 1` in exactly one warp, and the loops of all warps together run each `v` in `range(0, n)` exactly once.

   Such a statement is read as the CTA loop `for v in range(0, n):` whose body issues each call as a CTA-scope `putmem_signal_nbi_block` call with the same arguments, issued by the CTA in its program order, in ascending `v`. First assumption beyond the source: each call, which the 32 threads of one warp issue together, is issued by the CTA as one agent; the calls of different warps are issued in ascending `v` and before the CTA's work between the end of the statement and the next barrier, although the warps run concurrently, other warps may perform that later work first, and the source has no barrier at the end of the loop. The entry barrier orders every earlier operation of every thread of the CTA before the calls, which the source does state. Second assumption beyond the source, registered as the named trust assumption `warp_quiet_completes_warp_calls`: a warp's earlier warp-scope calls complete only once every thread of that warp has called `quiet`. NVSHMEM 3.6.5 does not contain this sentence; D7 is unchanged. Under it, the first CTA `quiet` after the statement, which every thread of the CTA calls, completes the calls, and the CTA `__syncthreads` that the exit condition requires immediately after it orders every thread's `quiet` before the CTA's later work; an NVSHMEM barrier alone does not complete them. Not covered: whether every target is served exactly once (the cover condition); a loop with another start, another step, a step `num_warps` that the kernel writes, or a bound that reads memory or a lane alias; `t` or `w` rebound before the loop; a binding, load, store, branch, loop, wait, `signal_op`, block-scope or other warp-scope call in the body; a signal operation other than `NVSHMEM_SIGNAL_ADD`; a target PE argument other than `v`; an argument that reads memory, `t`, `w` or a region name; the loop inside a SIMT region, between a lane-source call and its closing barrier, or under data-dependent control; a loop after CTA work without an entry barrier, or whose entry barrier is a grid barrier that is not cooperative; between the loop and the next barrier (a grid barrier that is not cooperative does not count), a `quiet`, `fence`, `membar`, or a write, atomic, NVSHMEM call or procedure call through a source parameter of the calls; an NVSHMEM barrier or sync call after the loop with no CTA `quiet` before it; a first `quiet` after the loop that is a thread's `quiet` (for example under `if t == 0:`) or is not immediately followed by a CTA `__syncthreads`; a source parameter whose range another pointer parameter can reach (cover condition (iii)); any code outside the coverage above. Reverse controls (refused): the start `t` instead of `w`; the start `w + 1`; the step `16` or another constexpr; a bound that reads memory; a bound that reads `t`; a binding in the body; a load in the body; a `putmem_signal_nbi_block` in the body; a `signal_op` in the body; `NVSHMEM_SIGNAL_SET`; the target PE `rank`; a source argument that reads `w`; the loop under a data-dependent condition; a CTA store before the loop with no barrier between; a `quiet` after the loop before the next barrier; a store through the source parameter after the loop before the next barrier; a `barrier_all_block` after the next barrier with no CTA `quiet` between the loop and it; the first `quiet` after the next barrier followed by a CTA store before a `__syncthreads`; a source argument `b + v`, where the pointer parameter `b` was rebound to `a + 1` before the loop, and a store through `a` after the loop and before the next barrier; `w` rebound before the loop; `t` rebound before the loop; a write to `num_warps`; a `fence` after the loop before the next barrier; a `membar` after the loop before the next barrier; thread 0's `quiet` as the first `quiet` after the loop; a `tl.atomic_xor` through a source pointer root after the loop before the next barrier; a procedure call through a source pointer root after the loop before the next barrier; the loop inside a SIMT region; the loop between a lane-source call and its closing barrier; the target shape in a declaration that does not enable the reading; a launch without `num_warps=` (refused by the D3 `check_sources.py`, cover condition (i)); a host that binds two metadata parameters to overlapping slices of `split_meta_buf` (refused by the D3 `check_sources.py`, cover condition (iii)).

No other exceptions are added.

**Not part of the clause.** The clause lists only what decision ck(b) adds. The existing limits of the checked adapter and the default front end still apply. An argument must be a stable name or literal; a pointer parameter also accepts a pointer plus an integer expression that reads no memory, which the adapter binds to a fresh alias just before the call (#1476 Q3 (a)). A call or barrier may lie in a loop only if the loop is `for i in range(…)` with a launch-determined header that is not made of literals only, and the loop body is path-checked as a fixed point (#1476 Q2 (i)). A scalar argument needs a known integer source. A helper may not `return` or take mutable parameters. A generated region whose inputs depend on CTA memory accesses or events is refused. Paths are limited to 8192. Binding `tl.cast(·, tl.int64)` is an elaboration convention, not part of the clause.

**Ordinary-IR exceptions.** Five Lean declarations (plus the registered Python-generated D4 persistent repair probe in `bench/dist/moe/moe_reduce_rs/check_sources.py`) set `tritonDist.inferImplicitRegions false` and keep the ordinary source IR; `scripts/check_implicit_region_exceptions.py` holds the allowlist. Signed by the user on 2026-12-06 (E1–E4, recorded on [#183](https://github.com/VeriInfra-Lab/VeriTile-2/issues/183#issuecomment-7458805334)), 2026-12-07 (E5, recorded on [#1213](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1213#issuecomment-7483278733)), and 2026-12-08 (E3 extension, d5-optout B, [#1273](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1273)):
- 2026-12-06, A14 ordinary-IR exception E1 (VeriTile.Bench.MoE.D4.moe_gather_rs_grouped_gemm_kernel.kernel), approved by the user (decision list cv Q4); the manual cut point of `bench/dist/moe/moe_reduce_rs/Proofs/Producer.lean` (`counterCut`) is outside the exception.
- 2026-12-06, A14 ordinary-IR exception E2 (VeriTile.Bench.MoeReduceRS.nonPersistentPublish), approved by the user (decision list cv Q4).
- 2026-12-06, A14 ordinary-IR exception E3 (VeriTile.Bench.MoeReduceAR.nonPersistentPublish), approved by the user (decision list cv Q4), on condition: a regionPrograms = none theorem with #axiomsClean is added in the signing PR; extended 2026-12-08 (owner decision list d5-optout, option B, [#1273](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1273)) on E5-style conditions: used for proofs only through `private def counterCut` in `bench/dist/moe/moe_reduce_ar/Proofs/Producer.lean` (plus `d5NonPersistentPublishNoRegionRoster` in `tests/lean/dist/MoeReturn.lean`), with a mechanical check in `scripts/check_implicit_region_exceptions.py` confirming nothing else references it.
- 2026-12-06, A14 ordinary-IR exception E4 (VeriTile.Bench.MoeReduceAR.persistentPublish), approved by the user (decision list cv Q4), on condition: source correspondence only; a regionPrograms = none theorem and a no-consumer check are added; any proof over the D5 persistent loop brings its own loop-carried handoff and returns to the owner.
- 2026-12-07, A14 ordinary-IR exception E5 (VeriTile.Bench.MoE.D4.moe_gather_rs_grouped_gemm_persistent_kernel.kernel), approved by the user (decision list ec), on E1's conditions: used only through `counterCut` in `bench/dist/moe/moe_reduce_rs/Proofs/Producer.lean`, with a mechanical check in `scripts/check_implicit_region_exceptions.py` confirming nothing else references it; the standalone `MoeReduceRS.persistentPublish` excerpt is deleted.

The `regionPrograms = none` theorems are in `tests/lean/dist/MoeReturn.lean`. The no-consumer check for E4, the `counterCut`-only checks for E3 (`#1273`) and E5, and the Python-generated opt-out check are in `scripts/check_implicit_region_exceptions.py` (tested by `scripts/test_check_implicit_region_exceptions.py`).

**Affected:** D1 `cp_from_recv_buf`; K3 and K4, through the implicit-region clause; D2 `all_to_all_v_2d_kernel` (V1), through the lane-source call clause; D3 `all_to_all_v_2d_inter_node_kernel` (repaired), through the lane-source call clause, readings 1–2 and reading 3 (repairs C8 and C11).

| Field | Value |
| --- | --- |
| Affected kernels | D1 `cp_from_recv_buf`; K3 and K4 through the implicit-region clause; D2 `all_to_all_v_2d_kernel` (V1) through the lane-source call clause; D3 `all_to_all_v_2d_inter_node_kernel` (repaired) through the lane-source call clause, readings 1–2, reading 3 (repairs C8 and C11), the implicit-region closer (b′) (repair C16) and reading 4 (warp-strided metadata puts). |

Q5(d) release-side litmus candidate: the CTA copies or accumulates before thread zero issues its release, with no separating CTA barrier. The checker must reject this publication path. [Pinned `reduce_scatter.py` lines 318–335](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L318-L335).

**Claim boundary (DL-16, [#272](https://github.com/VeriInfra-Lab/VeriTile-2/issues/272)).** Theorems relying on A14 (K3, K4, D1, D2, and D3) prove CTA-to-thread and thread-to-CTA handoffs only under the assumed entry/exit barrier semantics of explicit, implicit, and lane-source SIMT regions, and do not verify that compiler lowering preserves those IR barriers or matches the launched block size.

**D1 and D2 V1 source variants (#1791).** The separate variants generated by `scripts/bench/a14_variants.py` place an explicit `__syncthreads()` before and after each of four sites under D8. D1 brackets the intra-node K11 call disabled by the fixed host. D2 V1 brackets the PID-zero K11 call, the SIMT exchange and the trailing K11 call in both the fixed and aligned variants. These source boundaries need no inferred compiler barrier. Each affected entry checks 32 warps and 1024 threads at compile time. The one-dimensional block (1024, 1, 1) additionally requires actual use of the pinned CUDA launcher. The source changes establish neither compiler preservation nor transfer of existing proofs to these variants.

### A15 `t05_host_scatter_copy`

| Field | Value |
| --- | --- |
| Name | `t05_host_scatter_copy` |
| Class | semantic source |
| Status | Re-signed by the owner on 2026-12-18 (owner list 46 item 2 ([#1790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1790), package [PR #1837](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1837) head `a65e58926`)). Statement SHA-256 `735ace91b8bbb11bf23d7cb321d670f997e57343fac13c431d2844b3ae2c325c` (pinned by `scripts/check_registry_affected_kernels.py`). Approved by the user on 2026-12-04 with three edits (decision list by, item 3, the K10 sign-off package for [#158](https://github.com/VeriInfra-Lab/VeriTile-2/issues/158) and [#1035](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1035)): class semantic source, and a premise in Lean. previous Statement SHA-256 `0fa28a0d94ea7bef31414801abe024e6c55e35e16bdb93f84b13d6bfc66aa11b`. |
| Statement | In the ordinary T05 path at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, each rank calls the host loop `intra_node_scatter` (T05:171–200) once, at T05:213, on its current stream. For each sending rank `src`, the loop has the effect of one serial copy agent. With `n = local_world_size` and `rows = M_per_rank`, that agent reads exactly `src`'s input cells `(peer·rows + i)·cols + j` for every peer `peer`, every `i < rows` and every `j < cols`. It writes exactly the cells `(src·rows + i)·cols + j` of each peer's symmetric scatter buffer, its own buffer included. Each written cell receives the stored BF16 value of the matching input cell unchanged. The agent writes no other cell, never faults and terminates. Its writes are ordinary (non-atomic) writes by that agent. |
| Source or rationale | The loop computes `remote_local_rank = (local_rank + i + 1) % local_world_size` (T05:192) and calls `remote_buf.copy_(local_buf)` (T05:200) on contiguous row slices (T05:194–198) of the same dtype, `torch.bfloat16` (T05:254, 257–260). The comment at T05:199 says that the copy engine does the copy with `cudamemcpy`. The PyTorch documentation says "Copies the elements from src into self tensor and returns self" and that `src` "may … reside on a different device". It states no agent, atomicity, write granularity or peer-memory visibility. A peer's scatter buffer is the tensor that `nvshmem_create_tensors` obtains from `nvshmem.core.get_peer_tensor` ([`utils.py:257-272`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L257-L272)), which nvshmem4py 3.6.5 documents as based on the `peer_buffer` API, a "wrapper of nvshmem_ptr" ([`interop/torch.py:143-151`](https://github.com/NVIDIA/nvshmem/blob/v3.6.5-0/nvshmem4py/nvshmem/core/interop/torch.py#L143-L151)). The NVSHMEM 3.6.5 `nvshmem_ptr` entry (E-NV17) documents only ordinary loads and stores through that address: "After that, ordinary loads and stores to dest may be performed." It gives no guarantee about when those stores become visible and does not mention `cudaMemcpy` or the copy engine. The eventual-visibility guarantee of "Using NVSHMEM" covers "updates made by using NVSHMEM APIs", which `copy_` is not. [T05 scatter loop](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py#L171-L200) · [T05 host call](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py#L203-L221) · [`Tensor.copy_`, PyTorch 2.15 documentation, accessed 2026-12-04](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.copy_.html) · [`nvshmem_ptr`, NVSHMEM 3.6.5, accessed 2026-12-04](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/setup.html#nvshmem-ptr) · [Using NVSHMEM 3.6.5, accessed 2026-12-04](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/using.html). No front end translates host Python. When `check_sources.py` checks the host call order of T05:203–221, it replaces `intra_node_scatter` with a recording stub (`check_sources.py:97`). The copy loop is therefore transcribed by hand and checked by no tool. |
| Affected kernels | K10, `kernel_ring_reduce`, in this T05 host invocation: its tiles read the scatter cells that the copies write. K11 reads and writes no copied cell. It only follows the copies on the stream (A12). |
| Beyond documentation | The named premise covers how the launch adapter represents the host copies. It does not cover native host execution. The following are not modeled: CPython execution of T05:171–200, the PyTorch dispatch, the CUDA driver and copy engine, DMA transfer granularity and order, and how copy-engine writes to peer memory become visible. The assumption asserts only that this execution has the effect of the single segment above. It adds no ordering between ranks: A12, the K11 CAS pair and A8 still carry all synchronization. It covers neither the native K10 grid nor the allocation at T05:211. The model fixes `M = n·rows` exactly; the case where `M // n` leaves a remainder is outside it. |
| Event interface | None of its own. Rank `src`'s copy is the S4 payload segment `hostCopySeg rows cols src` ([`Tutorial05HostCopy.lean:48`](../../tests/lean/dist/Tutorial05HostCopy.lean)). It runs on the copy-engine proxy agent `Agent.cta ⟨src,[1]⟩` (`Stream.host`). As in A12, this agent differs from K11's `[0]` and from K10 block `b`'s `[b+2]`. The footprint is given by `copyReads` and `copyWrites` (lines 28–31) and the values by `copyValues` (line 44). The segment is the first program step of role `.copy src` ([`Tutorial05Whole.lean:61`](../../tests/lean/dist/Tutorial05Whole.lean)). The only event after it is A12's GPU release add on the rank's first stream word (`Tutorial05Whole.lean:50`). Only two things order them: A12 clause 3 orders the copies before the issuing rank's own K11 lanes; for other ranks, it is the K11 system-scope CAS release/acquire pair. |

In Lean, `Assumption.t05_host_scatter_copy` is the fourth premise of
`OrdinaryInvocation.pinned`. `t05`, `ordered_launch`, `ready_scatter_decode`,
`valid_output_on_completion`, `source_output_on_completion`,
`physical_ordered_launch`, `valid_output_on_physical_completion` and
`source_ordered_launch` report it, and so do their test clients
`registered_last_word`, `completed_last_word`, `tail_readback`,
`pilot_tail_readback` and `tail_source_ordered`.
`model_t05`, `physical_model` and `source_model` take the machine launch
directly and report none of A3, A8, A12 or A15. Like those three entries, A15 is
an `opaque … : Prop`, and a proof does not use its content. The definition
fingerprint of such an assumption depends only on its type, so A3, A8, A12 and
A15 get the same hash (`37361280…0e16`) in the frozen definition table when a
signed statement depends on them. The hash cannot tell which of these
assumptions a row means; only the row's name does.

### A16 `cuda_warp_shuffle_premise`

| Field | Value |
| --- | --- |
| Name | `cuda_warp_shuffle_premise` |
| Class | semantic source |
| Status | Signed by the owner on 2026-12-06 ([#1166](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1166), merged as `016651df7`; decision list ct, [#1137](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1137)). Registered in `VeriTile/Dist/Assumptions.lean` (`sourceOrRationale := "PrimitiveSources.md §7 A16"`), and cited by the ledger D2 row (K-M.5, #184, signed 2026-12-12) through the signed row `v1_executed_scan_allToAllV` (the gate-checked `v1_scan_allToAllV_i32` also carries the tag), within `i32` (`Route.exclScan < 2^31`). Before any ledger row cites A16, an independent review must confirm that the Lean premises match the signed text clause by clause, including the site's real `val`, real `delta`, and "same program point". The independent review of [#1255](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1255) confirmed the clause-by-clause match at the model level (for `i32`-range values), while the frontend links remain open for the lowered D2 body—(a) the oracle input equals each lane's real `val`, (b) `delta`/`srcLane` is uniform and non-negative, (c) the mask is `0xFFFFFFFF`, (d) the lanes are at the same program point, (e) `numWarps*32 = threadCount`, and (f) the values fit in `i32`—and until those links are proved, no ledger row may cite A16 for a theorem over the lowered body. The independent clause-by-clause check for the lowered D2 body was done in the [#1525](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1525) review (#1468 item 4): links (a)–(f) are proved, every clause matches, and clause 3 (`__shfl_sync`) is not used (`MAJOR_ALIGN ≤ 1`). Statement SHA-256 `e96d61e66db11f8118aaa09ae589d1f12e603cf1c731d22bfa8f04a46afd3cba` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | For an opt-in 1-D group-zero SIMT launch (`LaunchArgs.warpPremise := some oracle`) of `threadCount` threads (`0 < threadCount` and `threadCount % 32 = 0`) executing under uniform warp control within each 32-lane CUDA warp (`warpOf t = t / 32`, `laneOf t = t % 32`, `warpSize = 32`), we assume these PTX wrappers behave like the corresponding CUDA C++ intrinsics:<br>1. `laneid()` returns `t % 32` for every thread `t < threadCount`. *(Note: clause 1 is used by the `laneId` field (`CudaLaneIdPremise`) of `ScanOraclePremiseI32`, a premise of `v1_executed_scan_allToAllV` (D2), at the prelude's single `laneid()` site.)*<br>2. `__shfl_up_sync_i32(0xFFFFFFFF, val, delta)` with uniform non-negative stride `delta` and all 32 lanes of the warp active at the same program point returns lane `l - delta`'s `val` within the same warp when `delta ≤ l`, and keeps lane `l`'s own `val` when `l < delta` (no wrap-around across warp width 32; the lower-lane retention half is pinned by `shflUp_lower_lane_keeps_own_value` and `shflUp_wrapAround_violates_premise` in [`tests/lean/dist/WarpPremiseC1.lean`](../../tests/lean/dist/WarpPremiseC1.lean)).<br>3. `__shfl_sync_i32(0xFFFFFFFF, val, srcLane)` with uniform `srcLane < 32` (`Fin 32`) and all 32 lanes of the warp active at the same program point returns lane `srcLane`'s `val` within the same warp.<br>4. No memory ordering: neither `__shfl_up_sync_i32` nor `__shfl_sync_i32` implies a memory barrier or guarantees any memory ordering between threads (CU-PG §5.4.6.5, E-CU9: "These intrinsics do not imply a memory barrier. They do not guarantee any memory ordering."); `laneid()` likewise confers no memory ordering **(I)** (inference). Cross-lane memory ordering still requires an explicit synchronization primitive (such as `__syncthreads` or scoped atomics/fences).<br>5. Exclusions (not covered by A16): `__shfl_down_sync_i32` and `__shfl_xor_sync_i32`; sub-warp `width < 32`; partial or divergent masks where the source lane is inactive or exited; `Shmem.CopyKind.signalWarp`; non-uniform `delta` or `srcLane` across a warp; non-1-D blocks (`tid(1)`, `tid(2)`); agents outside group 0 or multi-group rosters; direct `__shfl_sync_with_mode_i32` with other modes or clamp values, and `__ballot_sync`; divergent lanes reaching the same site at different dynamic steps; and non-`i32` operands. |
| Source or rationale | We assume these PTX wrappers behave like the corresponding CUDA C++ intrinsics; they are not CUDA C++ constructs. In pinned Triton-distributed (`TD-LEC`, commit `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, `python/triton_dist/language/extra/cuda/language_extra.py`, read 2026-12-01), `laneid` reads the PTX register `%laneid` (`language_extra.py:492`), `__shfl_up_sync_i32` emits inline PTX `shfl.sync.up.b32` with clamp 0, and `__shfl_sync_i32` emits inline PTX `shfl.sync.idx.b32` with clamp 31. Cited CUDA documentation: CU-PG v13.5 §5.4.6.5 "Warp Shuffle Functions" and §5.4.6.6 "Warp `__sync` Intrinsic Constraints" ([`cpp-language-extensions.html`](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions), E-CU9, accessed 2026-12-05), plus §2.3.2 ("the first index x moves the fastest", supporting the flat 1-D thread index t; accessed 2026-12-05). Clause 4 for shuffles comes directly from CU-PG §5.4.6.5 ("These intrinsics do not imply a memory barrier. They do not guarantee any memory ordering."); CU-MM (E-CU2/E-CU3) does not mention shuffles and is not cited as evidence here; the `laneid` part of clause 4 is an inference **(I)**. |
| Affected kernels | K-M: [D2 `all_to_all_vdev_2d_offset.py`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py) host-launched roots `all_to_all_v_2d_kernel` and `all_to_all_v_2d_kernel_v2` (reaching `single_block_prefix_sum_kernel_scan_scan` and `warp_prefix_sum_kernel`). D3 `all_to_all_v_2d_inter_node_kernel` also reaches the prefix-scan warp shuffle path. Explicitly excluded: the `gemm_rs` root ([`gemm_rs_threadblock_swizzle.py:69`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/gemm_rs_threadblock_swizzle.py#L69), uses `__shfl_down_sync_i32`) and `threadblock_swizzle_allgather_gemm_kernel` ([`ag_gemm_threadblock_swizzle.py:52`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/ag_gemm_threadblock_swizzle.py#L52)). |
| Beyond documentation | 1. **PTX-wrapper-to-CUDA-C++ bridge:** `TD-API` and `TD-SEM` do not document `laneid`, `__shfl_up_sync_i32`, or `__shfl_sync_i32`. Treating the PTX-level wrappers (`%laneid`, `shfl.sync.up.b32` clamp 0, `shfl.sync.idx.b32` clamp 31) as the CUDA C++ intrinsics and lane-ID definition (`CU-PG` §§5.4.6.5–5.4.6.6) is explicitly part of this assumption.<br>2. **`warpSize = 32` and warp index `t / 32`:** fixing `warpSize = 32` and assigning flat 1-D group-zero SIMT thread `t` to warp `t / 32` and lane `t % 32` is beyond Triton-distributed's documentation; CU-PG v13.5 §1.2.2.2 ("threads are organized into groups of 32 threads called warps") and §3.2.2.2 ("each warp contains threads of consecutive, increasing thread IDs with the first warp containing thread 0"; "the warp size, which is equal to 32") are quoted as supporting evidence only (E-CU10).<br>3. **Bit-width discipline in `WarpPremiseOracle`:** `Segments.lean`'s `WarpPremiseOracle` carries Lean `Int` scalars to match the frontend IR's `TileDType.int` scalar registers, whereas `__shfl_up_sync_i32` and `__shfl_sync_i32` transfer 32-bit `i32` values; callers proving arithmetic properties must either work over `BitVec 32` or explicitly state and discharge 32-bit non-overflow. |
| Event interface | None of its own. Under `LaunchArgs.warpPremise := some oracle`, `lowerWarpPremise` in [`VeriTile/Dist/Frontend/TritonDist/Segments.lean`](../../VeriTile/Dist/Frontend/TritonDist/Segments.lean) emits zero events and zero memory reads, writing only the scalar destination register and incrementing `Cursor.warpStep`. Default M7 lowering (`warpPremise = none`) is unchanged. |

**Claim boundary (DL-17, [#1530](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1530)).** D2 and D3 theorems citing A16 prove prefix-scan behavior only for 32-lane uniform warps with `i32`-range operands under the assumed CUDA-intrinsic behavior of the PTX shuffle and lane-ID wrappers, and do not prove the PTX implementation, warp-size/layout assumptions, non-`i32` values, or excluded shuffle modes.

### A17 `t08_reset_before_peer_write`

Notation shared by A17 and A18. Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a` (`reduce_scatter.py` SHA-256 `3704556b50fe…`, re-checked 2026-12-08 against the raw file). `RS:L` is a pin line of `python/triton_dist/kernels/nvidia/reduce_scatter.py`. VeriTile-2 carries only the patched copy `bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py` ("fixed"); its line = pin line + 3 for L ≤ 166, + 4 for 167 ≤ L ≤ 550, + 14 for 551 ≤ L ≤ 569, + 15 for L ≥ 571 (`diff`: fixed:170 is added after pin 166, so the pin RS:167 barrier is fixed:171; fixed:555–564 are added; pin RS:570 is replaced by fixed:584–585). Lines used below:

| Pin | Fixed | What |
| --- | --- | --- |
| RS:105–106 | 108–109 | `reset_barriers`: `self.signal_bufs[self.local_rank].fill_(0)` |
| RS:261 | 265 | `to_rank = (rank - 1 + num_ranks) % num_ranks` |
| RS:272–273 | 276–277 | `cur_out = … else buffer`; `add_continuous(src, buffer, cur_out)` (K21) |
| RS:277, RS:279 | 281, 283 | `dst.copy_(src)` (stage 0); `dst.copy_(buffer)` (later stages) |
| RS:280 | 284 | `_set_signal_cuda(symm_reduce_flags[to_rank][segment], 1)` |
| RS:573–579 | 588–594 | full-mesh `cudaMemcpyAsync` into a peer's `scatter_bufs` rows |
| RS:612 | 627 | `ring_reduce(scatter_bufs_intra_node[local_rank], …)` on `ctx.reduction_stream` |
| RS:632 | 647 | `stream.wait_stream(reduction_stream)` |
| RS:828 | 843 | `nvshmem_barrier_all_on_stream(torch.cuda.current_stream())` |
| RS:830 | 845 | `ctx.reset_barriers()` |

Permalink base: `https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py`.

Terms. *Call i* is any call of `reduce_scatter_2d_op` (reached from T08:423) in a call of `gemm_rs_multi_node` that `perf_func` (PU:359–365) makes from T08:509–512; *call i+1* is the next one on every rank. *N* is `local_world_size`. For rank r, its ring successor is p = (r+1) mod N: the rank whose `to_rank` is r, so p writes r's cells.

In plain words: on the one-node ring, what rank r writes into its own ring flags and ring buffer rows in one call (the end-of-call reset to 0, and its K21 partial sums) counts as done before its successor writes the same words and rows in the next call. The successor's values are never overwritten by r's older ones.

| Field | Value |
| --- | --- |
| Name | `t08_reset_before_peer_write` |
| Class | semantic source |
| Status | Retired by owner list 39 item 10(e), decided 2026-12-15 and recorded 2026-12-16. The single-call T08 result does not use reset and write order across successive ring calls. No new proof may cite this entry. Preserve the historical Statement, guard and hash for replay. Repeated-call reuse requires separate evidence. Historical status: signed by the owner on 2026-12-08 ([#1274 decision](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1274#issuecomment-7522601625); decision list d, item d5; Statement SHA-256 `403eae4a22616fdb703cb9874c8fcad29b30fcf385b75ee8ad64f66b2c65a0b0`, the signing sentence names the event interface of option (a) and connectivity choice (a)). Registered in `VeriTile/Dist/Assumptions.lean` (`sourceOrRationale := "PrimitiveSources.md §7 A17"`), with its guard `T08PeerWrite.resetOrdered` registered as a trust-report component. **Cited by no result.** `scripts/check_assumption_citers.py` fails on any declaration outside the owner-signed allowlist that mentions the assumption, its guard, or a declaration that does (closure). |
| Statement | In tutorial 08 at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, on the ring arm of `reduce_scatter_multi_node` (`has_fullmesh_nvlink()` false, [RS:807–808](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L807-L808)) with one node (`nnodes = 1`), let r be a rank, p = (r+1) mod N its ring successor, and i ≥ 1. Let W_r be r's writes of call i to these cells of r: (1) the reset `signal_bufs[r].fill_(0)` at [RS:830](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L828-L831) → [RS:105–106](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L105-L106), restricted to the second half `rs_per_node_signal_bufs[r]` (the ring `symm_reduce_flags` words); (2) the K21 stores of [RS:273](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L268-L273) into r's own `scatter_bufs` rows at the non-final stages, where `cur_out = buffer` ([RS:272](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L272)). Let W_p be p's writes of call i+1 to the same cells: the flag SET `_set_signal_cuda(symm_reduce_flags[r][segment], 1)` at [RS:280](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L280) and the copies `dst.copy_` at [RS:277 and RS:279](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L276-L279) into r's `scatter_bufs` rows. Suppose (a) every write of W_r is stream-ordered on r's `rs_stream` before r's on-stream world barrier at [RS:828](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L828) of call i+1, and (b) every write of W_p is stream-ordered on p's `rs_stream` after p's RS:828 of call i+1, each by a registered use of `same_rank_current_stream_order`. Then every write of W_r happens before every write of W_p to the same cell. This holds for every NVSHMEM connectivity class of the run, including `NVSHMEMI_JOB_GPU_LDST` and `NVSHMEMI_JOB_GPU_LDST_ATOMICS`. Nothing is assumed for any other cell, call pair, rank pair, path or operation; reads are A18. |
| Source or rationale | Survey #1274 rev 2, §4 rows "Ring `symm_reduce_flags`" and "`scatter_bufs`", §5 row 3. **Execution order is documented:** in-order streams (CUDA Programming Guide 12.6 §3.2.8.5; v13.5 §2.5.5), an on-stream NVSHMEM operation "is not performed until it reaches the head of the stream" and blocks later stream work until it completes (NVSHMEM 3.6.5, CUDA model, Work Submission and Nonlocal Operations), and the barrier returns only after every PE has called it (NVSHMEM 3.6.5 `nvshmem_barrier_all`, `nvshmem_barrier`). **The memory effect is contested, not absent:** the barrier "ensures completion of all previously issued memory stores and remote memory updates" (E-NV13 and the `barrier_all` text), and `nvshmem_sync` "only ensures completion and visibility of previously issued memory stores" in contrast with the barrier; against this, the barrier Notes say ordering APIs "only order communication operations", and NV-ORD requires stores by another thread to be "made visible to the calling thread according to the rules of the memory model" first. The peer's writes are a driver stream write (`cuStreamWriteValue64`, CO:387–400) and copy-engine copies, not NVSHMEM operations; the only NVSHMEM text on non-NVSHMEM writes to symmetric memory concerns host `cudaMemset`/`cudaMemcpy` and prescribes a host stream synchronization (NV-CUDA, "Implicitly Asynchronous cudaMemcpy"). In the repository, §5.9 precondition (d) (#1181, B2) keeps plain stores and copy-engine writes off the barrier agent, so the §5.9 rendezvous supplies no such edge. The recording-backend replays `check_ring_reuse.py` and `check_ring_reuse_n4.py` show that without the second RS:828, p's SET reaches r's flag before r's reset and r blocks at RS:270. NVSHMEM 3.6.5 pages accessed 2026-12-08: [collectives](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/collectives.html), [ordering](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html), [CUDA model](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/cuda-interactions.html). |
| Affected kernels | Tutorial 08, single-node ring: the reset at RS:830 (a PyTorch fill on `rs_stream`), K21 `add_continuous_kernel` ([RS:182](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L182), launched at RS:273), the stage copies RS:277/279 and the driver SET RS:280 of `reduce_scatter_ring_push_1d_intra_node_ce` ([RS:243–281](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L243-L281)), across the barrier RS:828. |
| Excludes | The ready words `scatter_signal_bufs` (first half; same-rank use rows, item 1). Reads of any of these cells (A18; the owner's flag waits at RS:270 need no read premise because they precede r's own reset on the same stream, survey §4 [I]). The first call (initial flag zero, fixed:170; separate K19 first-use finding). The full-mesh arm (no cross-PE flag; its `scatter_bufs` use is read-only, A18). Two or more nodes (the multi-node ring fails on the host at RS:540, #1204). The repaired ring with a signal-carrying put and device wait (a waited signal word is to be updated only by signal operations, NV-SYNC; a reset there needs `nvshmemx_signal_op(…, 0, NVSHMEM_SIGNAL_SET, …)` or a new decision). `p2p_bufs`, `rs_per_node_bufs`, `gemm_out`, `output`. Visibility at any third PE. Termination and matched barrier participation. Any order within one call. |
| Results that would cite it | None today. A future repeated-call T08 theorem on the single-node ring (call i → call i+1, hence the call-120 output checked at T08:519–522), and any extension of the two-call coverage results `Proofs/RingReuse.lean` / `Proofs/RingReuseN.lean` (#1184) from a counter calculation to an ordered memory result. |
| Beyond documentation | That completion of r's plain stores (a fill kernel's and K21's stores) stream-ordered before r's on-stream barrier orders them before p's non-NVSHMEM writes (driver stream write, copy-engine copy) stream-ordered after p's matching barrier: reading the barrier's "memory stores" to cover these stores and the later peer writes, despite the "communication operations" Note and NV-ORD's same-thread qualification. It does not depend on §5.9's transfer-completion semantics and adds no rendezvous edge. Connectivity: the entry covers every connectivity class, because it uses only the barrier's rendezvous; §5.9 still makes no claim for `NVSHMEMI_JOB_GPU_LDST{,_ATOMICS}` runs (list bh (ii)), so a result on such a run cannot cite §5.9 for a transfer. The bookkeeping pair of the Event interface also orders, by transitivity, every happens-before predecessor of a covered write before the peer's covered writes and their successors. A result may use that order only for the cells named in the Statement; any other use needs its own rule. This reading is adopted only for the operations named in the Statement; it is not a reading of NVSHMEM barrier semantics for any other line, kernel or tutorial. |
| Event interface | As for the B3(b) entries, an opaque guard `ordered` over a use record (owner r, writer p, call i+1, the cell set, r's and p's RS:828 occurrences and the two (a)/(b) stream-order witnesses) admits one bookkeeping pair on a fresh model-private word of rank r, disjoint from all source cells: a release increment after the completion of each write of W_r, and an acquire wait for their count before p's first write of W_p, at system scope (`.sys`, which covers both ranks). No source operation uses the word. §5.9's plan, (d) and `Call.RunAdmitted` are unchanged. The Lean names are fixed by the implementing ticket. |

In Lean, `Assumption.t08_reset_before_peer_write` is a definition whose body is the opaque guard `T08PeerWrite.resetOrdered : Prop`, and `Assumption.t08_read_before_peer_write` (A18) one whose body is `T08PeerWrite.readOrdered : Prop`. Both guards are listed in `builtinTrustAssumptionComponents`, so a theorem that depends on a guard alone is reported under its owner. The use record and the bookkeeping pair of the Event interface, and with them the guards' parameters, are fixed with the first citing theorem, which also adds the kernel-level transitive citation check and is added to the allowlist by name in its sign package.

### A18 `t08_read_before_peer_write`

In plain words ("对端先读、本端后写", seen from the writer): rank r's reads of its own reduce-scatter buffer rows in one call count as done before another rank writes new data into those rows in the next call. The reads never see next-call data.

| Field | Value |
| --- | --- |
| Name | `t08_read_before_peer_write` |
| Class | semantic source |
| Status | Retired by owner list 39 item 10(e), decided 2026-12-15 and recorded 2026-12-16. The single-call T08 result does not use read-before-reuse order across successive ring or mesh calls. No new proof may cite this entry. Preserve the historical Statement, guard and hash for replay. Repeated-call reuse requires separate evidence. Historical status: signed by the owner on 2026-12-08 ([#1274 decision](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1274#issuecomment-7522601625); decision list d, item d5; Statement SHA-256 `36062209601678021a70ec9a0b31988acd39d173f73c44de21075e55ec4de3c4`, the signing sentence names the event interface of option (a) and connectivity choice (a)). Registered in `VeriTile/Dist/Assumptions.lean` (`sourceOrRationale := "PrimitiveSources.md §7 A18"`), with its guard `T08PeerWrite.readOrdered` registered as a trust-report component. **Cited by no result.** `scripts/check_assumption_citers.py` fails on any declaration outside the owner-signed allowlist that mentions the assumption, its guard, or a declaration that does (closure). |
| Statement | In tutorial 08 at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, let r be a rank and i ≥ 1. Let R_r be r's reads of call i of r's own `scatter_bufs` rows: on the ring arm with one node, the K21 loads of `buffer` at [RS:273](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L268-L273) and the copy read `dst.copy_(buffer)` at [RS:279](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L279); on the full-mesh arm (RS:809–810) with one node, the reads of `scatter_bufs_intra_node[local_rank]` by `ring_reduce` at [RS:612](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L607-L613) (RS:780–790) on `ctx.reduction_stream`. Let W_q be the writes of call i+1 by a rank q ≠ r into the same rows: on the ring, by r's successor p at [RS:277 and RS:279](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L276-L279); on the full mesh, by each other local rank q at [RS:573–579](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L573-L579). Suppose (a) every read of R_r is stream-ordered before r's on-stream world barrier at [RS:828](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L828) of call i+1 (ring: on `rs_stream`; full mesh: through the join at [RS:632](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L632) by a registered use of `same_rank_stream_join_order`, then on `rs_stream`), and (b) every write of W_q is stream-ordered on q's `rs_stream` after q's RS:828 of call i+1, each by registered uses of `same_rank_current_stream_order`. Then every read of R_r happens before every write of W_q to the same cell, so no read of R_r returns a value written by W_q. This holds for every NVSHMEM connectivity class of the run, including `NVSHMEMI_JOB_GPU_LDST` and `NVSHMEMI_JOB_GPU_LDST_ATOMICS`. Nothing is assumed for any other cell, call pair, rank pair, path or operation. |
| Source or rationale | Survey #1274 rev 2, §4 row "`scatter_bufs`" (read half), §5 row 3 item (3), §6 gap 1. No NVSHMEM 3.6.5, CUDA 12.6 or PyTorch 2.8 text covers a PE's reads before a barrier relative to a peer's later writes (survey §3.1 "Not found"). §5.9 non-claim (verbatim): "Ordering of earlier stream work's reads before a peer's later write (reuse of a buffer after the barrier): (d) removes the B3(b) route into the barrier agent, so such an order needs its own named assumption." The execution-order facts are as in A17. |
| Affected kernels | Tutorial 08: ring K21 `add_continuous_kernel` (RS:182, at RS:273) and the RS:279 copy; full-mesh `ring_reduce` (RS:780–790, at RS:612); the writers RS:277/279 (ring) and the `intra_node_scatter` copies RS:573–579 (full mesh, `cudaMemcpyAsync`). |
| Excludes | Writes by r itself into its own rows (on the full mesh, the i = L−1 iteration copies into r's own buffer: same-rank, ordered by use rows). Reads of the ring flags (covered by A17 together with same-stream order). The ready words. The first call. Reads or writes within one call (including the RS:608 barrier inside a full-mesh call). Two or more nodes on either arm: the multi-node ring fails at RS:540; on the multi-node full mesh the first later `rs_stream` work after RS:632 is the RS:815 barrier, and `p2p_bufs`, `rs_per_node_bufs`, the K20 `putmem_block` (RS:472–490) and the inter-node copies are not covered. Visibility at any third PE; termination. |
| Results that would cite it | None today. A future repeated-call T08 theorem for the single-node ring (reads at RS:273/279) and for the full-mesh arm (reads at RS:612), with A17 on the ring. |
| Beyond documentation | The whole order: that reads complete (their returned values fixed) before r's on-stream barrier in a way that excludes a peer's later non-NVSHMEM write stream-ordered after the matching barrier. No admitted source states this for reads. Connectivity: as A17 (every class; §5.9 still silent for LDST runs). The bookkeeping pair of the Event interface also orders, by transitivity, every happens-before predecessor of a covered read before the peer's covered writes and their successors. A result may use that order only for the cells named in the Statement; any other use needs its own rule. This reading is adopted only for the operations named in the Statement; it is not a reading of NVSHMEM barrier semantics for any other line, kernel or tutorial. |
| Event interface | As A17: an opaque guard `ordered` over a use record (owner r, writer q, call i+1, the cell set, r's and q's RS:828 occurrences, the (a)/(b) stream-order witnesses, and on the full mesh the RS:632 join use) admits one bookkeeping release by r after the completion of each covered read and an acquire wait by q for their count before its first covered write, on a fresh model-private word of rank r at system scope (`.sys`). No source operation uses the word; §5.9 is unchanged. |

### A19 `tilelang_barrier_phase_reading`

**Signed by the owner on 2026-12-12** (owner list 9, item 1; #1362, A3.7 step 2 of #89;
owner decision Q2 (a) of 2026-12-09; owner decisions of 2026-12-10 on the sign package,
1 (a) to 5 (a) with 4 (b), and on #1298, Q1 (b)). The entry, the rows of section 5.10 and
their eight Lean statements are signed together. `R9:L` below is line L of the pinned example
`TL:examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py`
(TileLang census root 9).

In plain words: in base TileLang kernel code an mbarrier counts arrivals and
loaded bytes phase by phase. A wait on a parity waits for one particular phase
to finish. What a thread wrote before an arrival counted in that phase or an
earlier one, and what a TMA load counted there wrote, is visible to a thread
after its wait returns. Only the parity operands 0 and 1 are read. Named barriers are not
read.

| Field | Value |
| --- | --- |
| Name | `tilelang_barrier_phase_reading` |
| Class | semantic source |
| Status | Signed by the owner on 2026-12-12 (owner list 9, item 1, the #1362 sign package of PR #1475; Statement SHA-256 `92158a2cc9afe7b7adb475e5ca63e0c5f9d0ecc3b4efda055d786536d8c9fb3a`). Registered in the built-in registry of `VeriTile/Dist/Assumptions.lean` (`sourceOrRationale` starts with "PrimitiveSources.md §7 A19") |
| Statement | In kernel code of TileLang at `35850c06875bcc84751417982bf7b4d662bafdbc`, inside one thread block. An element `b` of a `T.alloc_barrier` allocation with arrive count N goes through phases 0, 1, 2, …. Let X be the transaction count that each phase of `b` expects: the `tx` operands of the `T.mbarrier_expect_tx` calls on `b` in that phase plus the byte count of each `T.tma_copy(…, barrier=b)` load issued in it, the same X for every phase. Phase k completes once N arrivals and loads with X bytes in total have been counted in it. Each call of `T.mbarrier_arrive(b)` is one arrival of the calling thread. A `T.tma_copy(…, barrier=b)` load is issued once by the threads that reach the call together (the leader election of E-TL4); it completes by writing its destination and counting its byte count in the phase. `T.mbarrier_wait_parity(b, p)` stands for the phase k with k mod 2 = p that the calling thread has reached, k = −1 standing for no phase (the call then returns at once); it returns only after phase k has completed. Every access that a thread performs before an arrival counted in phase k or an earlier phase, and every write of a load counted in phase k or an earlier phase, happens before every access that a thread performs after its wait for phase k returns; the order is the happens-before of the CUDA C++ memory model (E-CU2). Nothing is assumed: when an arrival or a load of a later phase is counted before phase k completes; for a wait that lags its barrier by two or more phases; for a parity operand other than 0 and 1; for a phase whose arrivals or bytes differ from N and X; for `T.mbarrier_arrive` with `cta_id`, `T.mbarrier_arrive_expect_tx`, `T.barrier_arrive`, `T.barrier_wait`, a `tma_copy` with `cluster_mask` and a `tma_copy` store; for the named barriers `T.sync_threads(id, count)` and `T.named_barrier_arrive(id, count)` |
| Source or rationale | E-TL1 to E-TL3: the docstrings say only "Arrive at memory barrier.", "Set expected transaction count for memory barrier." and "Wait for memory barrier parity condition."; the example in the docstring of `mbarrier_wait_parity` pairs an arrival after a copy with a wait before the use ("Producer signals data ready", "Consumer waits for producer data") and states no memory order. E-TL4: the load "will arrive at this barrier with expected byte count. The user must wait on the same barrier via T.mbarrier_wait_parity()". Why the kernel needs this reading: in root 9 the consumer role reads the shared tiles that the producer's two loads write, and the producer reuses a stage only after the consumer's arrival on the other barrier of the pair; without it both are races (an inference; nothing was run). No TileLang kernel in scope calls a named barrier or passes a parity operand other than 0 or 1 (root 9 has `num_stages = 2`), so the entry reads neither (owner decisions of 2026-12-10: point 1 (a) of #1362, Q1 (b) of #1298). The protocol model of #1298 (`VeriTile/Dist/MbarrierRing.lean`) also carries an `exact` reading of such operands; no source supports it |
| Affected kernels | TileLang root 9, `example_warp_specialize_gemm_barrierpipe_stage2.py` (`matmul`), the waits at `R9:30` and `R9:43`, the loads at `R9:31–40`, the arrivals at `R9:41` and `R9:45` |
| Beyond documentation | The phase and transaction-count protocol, the phase that a parity operand names, and that the mbarrier orders memory |
| Event interface | The mbarrier is `Counter.word b`, with `b` in the barrier space of the CTA. An arrival is `Event.bump` (add 1, `atomic cta release`). A load is a transfer of the role whose completion adds its byte count to the word (`atomic cta release`). `T.mbarrier_expect_tx` has no event; its count is part of the per-phase weight N + X. The wait for phase k is `Event.wait (.word b) .ge ((k+1)·(N+X))` with `atomic cta acquire`. Lean: `Primitive.TileLangSync.underReading`, whose premise is this entry |

### A20 `d6_fixed_allgather_gathered`

**Signed by the owner on 2026-12-11** ([#190](https://github.com/VeriInfra-Lab/VeriTile-2/issues/190), owner
decision #190-Q1 (a) of 2026-12-10; signed in the D6 sign package). The entry is registered
in Lean. `F:L` below is line L of the fixed dispatcher
[`allgather_group_gemm_fixed.py`](../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py).

In plain words: on the fixed D6 path each rank gathers every rank's input with a synchronous
`all_gather_into_tensor` and then launches the grouped-GEMM consumer on the same stream. When
the consumer's loads run, the gathered buffer holds every rank's input shard in rank order.

| Field | Value |
| --- | --- |
| Name | `d6_fixed_allgather_gathered` |
| Class | semantic source |
| Status | Re-signed by the owner on 2026-12-18 (owner list 46 item 2 ([#1790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1790), package [PR #1837](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1837) head `a65e58926`)). Statement SHA-256 `f6da071c7c01c9d6152fe18c3844ef3a84254e018e78af8bc61886273900ccd0` (pinned by `scripts/check_registry_affected_kernels.py`). Signed by the owner on 2026-12-11 (decision list 6, item 1, the D6 sign package for [#190](https://github.com/VeriInfra-Lab/VeriTile-2/issues/190)). Owner decision 2026-12-10, #190-Q1 (a): register like A15, a premise in Lean. Registered in `VeriTile/Dist/Assumptions.lean` (`sourceOrRationale` starts with "PrimitiveSources.md §7 A20"). previous Statement SHA-256 `7fa90e868b0d607f63c6b100f2f27210afc75f1aa29fa63b76d86f9ab091d8a8`. |
| Statement | This covers the fixed D6 path at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a` (`allgather_group_gemm_fixed.py`). Each rank `r` calls `gather_input` (F:427–433) from the dispatcher. It checks that the default process group's rank and size equal the context's. It allocates `gathered` with `a.shape[0]·num_ranks` rows and calls `torch.distributed.all_gather_into_tensor(gathered, a.contiguous(), async_op=False)`. The `kernel_consumer_m_parallel_scatter_group_gemm` launch passes `gathered` as `a_ptr` and its strides as `stride_am`, `stride_ak`. The row asserts that when the launch's loads execute, the following holds for every rank `q`, row `i < rows` and column `k < K`: the cell of `gathered` at row `q·rows + i`, column `k` holds row `i`, column `k` of rank `q`'s input shard. That is the signed S7.2 `allGather` at rank `r` (`Gathered` in `Contract.lean`). |
| Source or rationale | [PyTorch 2.8 distributed documentation, "Synchronous and asynchronous collective operations"](https://docs.pytorch.org/docs/2.8/distributed.html#synchronous-and-asynchronous-collective-operations), read 2026-12-11 (2.8 is the version of the pinned environment, `2.8.0+cu126`, see B3(b) `same_rank_stream_join_order`, Environment): "Synchronous operation - the default mode, when async_op is set to False. When the function returns, it is guaranteed that the collective operation is performed. In the case of CUDA operations, it is not guaranteed that the CUDA operation is completed, since CUDA operations are asynchronous. For CPU collectives, any further function calls utilizing the output of the collective call will behave as expected. For CUDA collectives, function calls utilizing the output on the same CUDA stream will behave as expected. Users must take care of synchronization under the scenario of running under different streams." The [`all_gather_into_tensor` entry](https://docs.pytorch.org/docs/2.8/distributed.html#torch.distributed.all_gather_into_tensor), read 2026-12-11: "Gather tensors from all ranks and put them in a single output tensor." The output tensor may be "(i) a concatenation of all the input tensors along the primary dimension". The prose states no order of the concatenation; the entry's two-rank example shows rank 0's input first (`tensor([1, 2, 3, 4])` from `[1, 2]` on rank 0 and `[3, 4]` on rank 1). The rank-ordered PE layout uses the guard in `gather_input` and the rank-ordered default process group that the fixed dispatcher requires. Two CPU/Gloo ranks ran the exact `gather_input` callable (REPORT "Fixed public path"); that run exercises the guard and the layout only. |
| Affected kernels | D6 `kernel_consumer_m_parallel_scatter_group_gemm`, the fixed consumer: the A loads at F:587. |
| Beyond documentation | "Will behave as expected" is read as the value premise above: the documentation does not define it. That the concatenation is in group-rank order: the documentation shows it only in the two-rank example; the guard in `gather_input` makes the group rank equal the context rank. Not modelled: the transfers of NCCL or another backend, the CUDA stream machinery, the allocation, and FP16 bit patterns (cells hold the stored values). The row is a value premise at the GEMM launch and adds no ordering edge between ranks. The same-stream submission of the consumer is A12 clause 4 since 2026-12-18 (owner list 46 item 2), not part of this row. |
| Event interface | None of its own. In Lean, `Assumption.d6_fixed_allgather_gathered` is an `opaque … : Prop` premise of `consumer_launch`, next to the value premise `Gathered g x r (bufOf (σ₀.view (gridAgent rank 0)) a sam sak)` that states its content; as for A15, a proof does not use the opaque proposition's content, and `#print_trust_assumptions consumer_launch` reports it. |

In Lean, `Assumption.d6_fixed_allgather_gathered` is the premise `gsrc` of
`consumer_launch` ([`Launch.lean`](../../bench/dist/moe/allgather_group_gemm/Proofs/Launch.lean)).
`consumer_launch` and its non-vacuous instances `launch_instance` and `launch_values` report it. As for A3, A8, A12
and A15, the definition fingerprint of this opaque assumption depends only on its type, so a
frozen definition row for it gets the same hash (`37361280…0e16`); only the row's name tells
which assumption it is. A20 adds no row of section 5 and moves no row between treatments.

**Claim boundary (DL-18, [#1446](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1446)).** The D6 consumer theorems prove grouped-GEMM consumer correctness only conditionally on A20 (that synchronous `all_gather_into_tensor` delivers rank-ordered inputs) and the named routing-table premises, and do not prove the upstream all-gather collective, NCCL/stream implementation, or the unverified D6 routing kernels.

### A21 `d4_ring_signal_fence_cumulative`

**Signed by the owner on 2026-12-13** (owner list 13, item 1; D4 sign package for [#187](https://github.com/VeriInfra-Lab/VeriTile-2/issues/187); owner decision 2026-12-12, list 7, item 4, option (b) of the D4 fence question; text conditions of 2026-12-13, list 12, item 1). A22 is the reader side of the same cross-rank edge. `F:L` below is line L of the fixed D4 file [`moe_reduce_rs_fixed.py`](../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py) with the fence added; `U:L` is line L of the vendored [`moe_utils.py`](../../bench/dist/moe/moe_reduce_rs/moe_utils.py).

In plain words: in the fixed ring consumer, many CTAs of one rank write their partial results directly into the peer rank's buffer, and then only the last-arriving CTA's thread 0 calls `fence()` and sends the signal. NVSHMEM documents that a fence orders only the calling thread's own writes, unless other threads' writes have first been made visible to it under the memory model. The row assumes that the `acq_rel` counter chain does this, so the one fence orders every CTA's earlier writes to the peer before the signal. This is an inference from the CUDA and PTX memory models; no NVSHMEM text states it for writes of other CTAs.

| Field | Value |
| --- | --- |
| Name | `d4_ring_signal_fence_cumulative` |
| Class | semantic source |
| Status | Signed by the owner on 2026-12-13 (owner list 13, item 1, the D4 sign package for [#187](https://github.com/VeriInfra-Lab/VeriTile-2/issues/187); Statement SHA-256 `053835662885ac36fadf3d93c85be2ff414e6c7abdb11269945c6099a2bcf119`). Registered in `VeriTile/Dist/Assumptions.lean` (`sourceOrRationale` starts with "PrimitiveSources.md §7 A21"). A premise of the D4 ring theorems rooted at `RingConsumerDRF.ring_drf` (listed below), next to A22; of the D4 sign rows, `ring_implements_all` and `ring_completes` cite it. Its Statement is pinned by SHA-256 in `scripts/check_assumption_citers.py`. |
| Statement | This covers the ring consumer `reduce_topk_reduce_scatter_ring_intra_node_kernel` of the fixed D4 file at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, with the fence of decision (b). Fix one launch, one chunk `n_chunk`, one ring round with `rid = 0`, one segment, and the peer PE `peer` of that round. Let W be the stores that the CTAs of this rank's launch make into `peer`'s `symm_reduced_topk` buffer through the peer pointer (the `tl.store` at U:438, reached from the reduce helper call of the round) in that round, chunk and segment. Each such CTA then runs `__syncthreads()` (F:724), and its thread 0 runs `atomic_add(counter_this_chunk_ptr + segment, 1, scope="sys", semantic="acq_rel")` (F:726). Let T be thread 0 of the CTA whose `atomic_add` returns `npid - 1`. T runs `libshmem_device.fence()` (F:728) and then `libshmem_device.signal_op(symm_signal_this_chunk_ptr + segment, 1, NVSHMEM_SIGNAL_SET, peer)` (F:729). The row asserts: every store of W is delivered to `peer` before the signal update of that `signal_op`. That is, the fence of the signalling thread orders the earlier P2P writes of the other CTAs of the same launch before the signal. Nothing is assumed about when loads on `peer` observe W (the reader side), about any other buffer, line, kernel, chunk or round, about the pinned original (whose counter is `release`, not `acq_rel`), or about a launch without the fence. This row is an exception to decision D7 (section 6), under which a `fence` covers only the operations of the calling thread: it assumes that one `fence` covers stores of other CTAs, for this site only. |
| Source or rationale | Documentation, [NVSHMEM 3.6.5 ordering](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html#nvshmem-fence), notes of `nvshmem_fence` (E-NV28): "The nvshmem_fence routine can enforce memory store ordering only for the calling thread. Thus, to ensure ordering for memory stores performed by a thread that is not the thread calling nvshmem_fence, the update must be made visible to the calling thread according to the rules of the memory model associated with the threading environment." E-NV1: the fence orders operations "issued to a particular PE prior to the call" before "subsequent operations ... to the same PE"; E-NV3 lists memory stores under fence. W and the signal target the same PE. E-NV8 and E-NV10: without an ordering operation, a signal is not ordered with other transfers, and `signal_op` guarantees only atomicity, so the file without the fence has no documented order. Memory model (inference): `__syncthreads()` "strongly happens before any participating thread is unblocked" (E-CU7), so a CTA's stores happen before its thread 0's `atomic_add`; each `acq_rel` RMW on the counter continues the release sequence, so every earlier CTA's release synchronizes with T's acquire (E-CU3, E-CU4); happens-before is transitive, so W happens before T's fence. The PTX model states the same as cumulativity: "The transitivity of base causality order accounts for the 'cumulativity' of synchronizing operations" ([PTX ISA, memory consistency model](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model), read 2026-12-11). The counter is accessed by threads of one GPU only, so its atomicity needs no A8 (E-CU5). The peer is another GPU, so the fence must be system scope; the NVSHMEM 3.7.2 headers implement the P2P-path fence as `__threadfence_system()` (`nvshmemi_common_device.cuh` 934–948); the 3.6.5 implementation was not checked. |
| Affected kernels | D4 `reduce_topk_reduce_scatter_ring_intra_node_kernel` (fixed file, F:724–729, and the stores at U:438), ring topology only. Not affected: the D4 a2a consumer and producers; other kernels with a plain P2P store followed by `signal_op` (`bench/nanogpt/allreduce/triton_dist/allreduce.py`, D3 `signal_op` sites), which this row does not cover. The signed D4 rows R1 (`ring_implements_all`) and R2 (`ring_completes`) rely on this row. Before the D4 signing, no signed row relied on the ordering this row states (survey of 2026-12-11 over T01–T08 and D1; the D2, D5 and D6 sources signed since contain no `signal_op` and no `fence`, checked 2026-12-12). |
| Beyond documentation | NVSHMEM 3.6.5 states only the condition ("made visible to the calling thread according to the rules of the memory model"); it gives no cross-CTA case. That the chain store → `__syncthreads()` → `acq_rel` counter RMW of each CTA → `acq_rel` RMW of the last arriver meets the condition is an inference from the CUDA C++ and PTX memory models. The same-CTA idiom (`__syncthreads`, one thread fences, then signals) appears only in later manuals (E-NV22, `latest only`, not relied on). The row depends on the `acq_rel` repair of the counter: with the pinned `release` counter the last arriver acquires nothing, and the fence would cover only its own CTA. Hardware NVLink behaviour was not checked. Decision D7, restated on 2026-11-21 (I7), does not assume that a `fence` after `__syncthreads` covers the stores of the other threads of the block; this row assumes more than that, stores of other CTAs, and is the only registered exception to D7. |
| Event interface | None of its own. In Lean, `Assumption.d4_ring_signal_fence_cumulative` is an `opaque … : Prop` premise of the D4 ring theorems. As for A15 and A20, no proof uses its content: in the signed model `signal_op` is a `.shmem .release` signal paired with the acquire wait, and the fence is its own `(.fence (.shmem .release), [])` event group, which adds no edge and no write. The premise makes the dependency visible: `#print_trust_assumptions` reports it, with A22, on the ring theorems instead of `none`. |

In Lean, the premise `fsrc : Assumption.d4_ring_signal_fence_cumulative` and the premise `wsrc` of A22 are taken by `RingConsumerDRF.ring_drf` and carried by every theorem that uses it: `ring_drf_zero`, `RingConsumerImplements.ring_safe`, `ring_implements_all`, `ring_implements_all_host`, `firstCall_implements_all` and `nonzero_implements_all`, `RingConsumerComplete.ring_completes`, `ring_completes_installed` and `firstCall_completes`, and the public client theorems `d4_ring_drf`, `d4_ring_completes`, `d4_ring_firstCall_implements_all`, `d4_ring_nonzero_implements_all` and `d4_ring_host_both_producers` ([`D4RingConsumer.lean`](../../tests/lean/dist/D4RingConsumer.lean)), as `gsrc` is for A20. `launch_sound`, the cut lemmas, `ring_can_complete`, `d4_ring_can_complete_firstCall`, the four negative controls and the a2a consumer do not carry them. The client pins the trust prints of the six D4 sign rows with `#guard_msgs`. As for A3, A8, A12, A15, A16 and A20, the definition fingerprint of this opaque assumption depends only on its type, so its frozen definition row gets the shared hash (`37361280…0e16`). A21 adds no row of section 5 and moves no row between treatments.

### A22 `d4_ring_signal_wait_acquire`

**Signed by the owner on 2026-12-13** (owner list 13, item 1; D4 sign package for [#187](https://github.com/VeriInfra-Lab/VeriTile-2/issues/187); owner decision 2026-12-13, list 12, item 1, condition (c) of the A21 question). `F:L` and `U:L` are as in A21. A21 is the writer side of the same cross-rank edge; this row is the reader side.

In plain words: in the fixed ring consumer, thread 0 of each CTA on the receiving rank waits with `signal_wait_until` for the signal that the sending rank's last arriver sets after its fence (A21). Then every thread of the CTA passes `__syncthreads()` and loads the partial results that the sending rank wrote into this rank's buffer. That these loads see the data delivered before the signal is the reader side of the edge. The documentation does not name it; it holds by decision D9 (section 6) and is kept as an explicit premise of D4. The NVSHMEM 3.6.5 and 3.7.2 device headers poll the signal through a volatile pointer. Neither wrapper calls a visibility helper after the wait. Version 3.8.0 adds a visibility operation after polling (section 10, item 3).

| Field | Value |
| --- | --- |
| Name | `d4_ring_signal_wait_acquire` |
| Class | semantic source |
| Status | Signed by the owner on 2026-12-13 (owner list 13, items 1 and 3, the D4 sign package for [#187](https://github.com/VeriInfra-Lab/VeriTile-2/issues/187); Statement SHA-256 `b721b8d2c941ad4c8fefd9a14fd22d80597ee38eb63e55080406e785e301176a`). Registered in `VeriTile/Dist/Assumptions.lean` (`sourceOrRationale` starts with "PrimitiveSources.md §7 A22"). A premise of the same D4 ring theorems as A21, rooted at `RingConsumerDRF.ring_drf` (listed under A21); of the D4 sign rows, `ring_implements_all` and `ring_completes` cite it. Its Statement is pinned by SHA-256 in `scripts/check_assumption_citers.py`. |
| Statement | This covers the ring consumer `reduce_topk_reduce_scatter_ring_intra_node_kernel` of the fixed D4 file at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, with the fence of decision (b). Fix one launch, one chunk `n_chunk`, one segment, and the round with `rid = 0` on a sending PE, with its peer PE `peer`, its stores W into `peer`'s `symm_reduced_topk` buffer and the signal update of its `signal_op` at F:729, all as in A21. On `peer`, in the round with `rid = 1` of the same chunk, which handles the same segment, thread 0 of each CTA runs `libshmem_device.signal_wait_until(symm_signal_this_chunk_ptr + segment, libshmem_device.NVSHMEM_CMP_EQ, 1)` (F:689–690), and every thread of the CTA then runs `__syncthreads()` (F:691). Let L be the loads that the threads of that CTA then make from `peer`'s `symm_reduced_topk` buffer through `bias_ptr` (the `tl.load` at U:435, reached from the reduce helper call at F:710). The row asserts: if the wait returns after reading the value 1 that this signal update wrote, then every store of W that was delivered to `peer` before the signal update is visible to the loads of L, so a load of L from a cell of W returns the value that W stored there. That is, the return of `signal_wait_until` acts as an acquire of the P2P writes delivered before the signal it observed; the block barrier then carries that order to the other threads of the CTA (D8). Nothing is assumed about whether W is delivered before the signal (the writer side, A21), about any other buffer, line, kernel, chunk or round, about loads that do not follow both the wait and the barrier, about the pinned original, or about a launch without the fence. |
| Source or rationale | The documentation does not name it; it holds by decision D9 (section 6) and is kept as an explicit premise of D4. NVSHMEM 3.6.5, `nvshmem_signal_wait_until` (E-NV11): it "blocks until the value contained in the signal data object, sig_addr, at the calling PE satisfies the wait condition", and "Implementations must ensure that `nvshmem_signal_wait_until` does not return before the update of the memory indicated by sig_addr is fully complete". Both sentences are about the signal word, not about other data. The Data Consistency passage orders "a wait or test call that is followed by a read operation" of the same PE, and the Point-To-Point Synchronization section that describes the routine opens with the order of remote updates (E-NV32); neither names `nvshmem_signal_wait_until` as such a wait call, and D9 is that reading. The FAQ (E-NV21): "For synchronization with flag, the application must use nvshmem_wait_until or nvshmem_test API. A plain while loop or if condition to check flag value is not sufficient. NVSHMEM needs to perform consistency operation to ensure that the data is visible to the GPU after synchronization using flag value." That states an intent for `nvshmem_wait_until` and `nvshmem_test`; it names neither `signal_wait_until` nor an order of the loads after it. E-NV27 orders a PE's updates "with respect to accesses performed by the target PE" through `nvshmem_fence`, which is the writer side (A21). Implementation: the installed NVSHMEM 3.7.2 headers implement `nvshmem_signal_wait_until` (`nvshmem_defines.h` 577–581) by `nvshmemi_wait_until` (`nvshmemi_wait_until_apis.cuh` 136–155), a loop of loads through a `volatile` pointer, and return `*sig_addr`; no fence follows the loop. The 3.8.0 release notes list "Fixed memory visibility after device-side signal waits" (E-NV25) and name no affected version. Neither the 3.6.5 nor the 3.7.2 source has a visibility call after the wait ([#1694](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1694), header comparison in [#1758](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1758)); section 10, item 3. |
| Affected kernels | D4 `reduce_topk_reduce_scatter_ring_intra_node_kernel` (fixed file, F:689–691, and the bias loads at U:435), ring topology only. Not affected: the D4 a2a consumer and producers. Other kernels that call `signal_wait_until` are not covered by this row and do not cite it; they rely on decision D9. The census of [#1583](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1583) (every call site at `main` `1d28ae9bb`, rechecked at `main` on 2026-12-13) found 7 signed rows whose proofs order payload data through the wait: K3 `k3_implementsAll`, K4 `k4_implementsAll` and `k4_completes` (T03), K6 `hostReturn_dispatch_correct` and `hostReturn_combine_correct` (T04), and K17 and K18 `t07_implementsAll` and `t07_completes` (T07). The D3 model (four sites of the fixed `all_to_all_vdev_2d_offset_inter_node` file) and V3.7 also read after the wait; the nine sites of nanogpt `allreduce.py` and the litmus and census files are used by no proof. |
| Beyond documentation | The documentation does not name it; it holds by decision D9 (section 6) and is kept as an explicit premise of D4. No NVSHMEM 3.6.5 sentence names `signal_wait_until` as a wait call of the Data Consistency passage (E-NV32); D9 is that reading. Section 5.3 reads the word that `signal_wait_until` waits on by E-NV11, E-NV12 and E-NV21, and the payload loads after it by D9. The order from thread 0 to the other threads of the CTA is D8 (E-CU7); in the signed model each ring consumer CTA is one agent (the whole-CTA reading of A13), so that step is not a separate event. Hardware NVLink behaviour was not checked. |
| Event interface | None of its own. In Lean, `Assumption.d4_ring_signal_wait_acquire` is an `opaque … : Prop` premise `wsrc` of the same D4 ring theorems as A21. As for A15, A20 and A21, no proof uses its content: the front end lowers `signal_wait_until` as a `.wait` with `.shmem .acquire`, which the signed `Mode.Pairs` reading pairs with the `.shmem .release` `signal_op` under `.ownRank`; `symm_hb` and `rf_symm_signal` (`RingConsumerDRF.lean`) take the HB edge from that pairing. The premise makes the dependency visible: `#print_trust_assumptions` reports it on the ring theorems. |

In Lean, `wsrc : Assumption.d4_ring_signal_wait_acquire` sits next to `fsrc` (A21) on every theorem listed under A21, and nowhere else. Its frozen definition row gets the shared hash (`37361280…0e16`) of opaque assumptions. A22 adds no row of section 5 and moves no row between treatments.

**Claim boundary (DL-19, [#1590](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1590)).** The signed D4 ring theorems prove cross-rank payload visibility only under the owner-signed inferred premises A21 (cross-CTA cumulative fence) and A22 (`signal_wait_until` acquire), and do not derive either side from NVSHMEM 3.6.5 documentation or verify hardware NVLink ordering.

### A23 `d3_signal_wait_acquire`

**Signed by the owner on 2026-12-15** (owner list 36, item 1; D3 sign package for [#185](https://github.com/VeriInfra-Lab/VeriTile-2/issues/185); drafted under owner list 35, S6 (a)). `L` line numbers are those of the repaired D3 file `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node_fixed.py` at `732a4bb81`; the file is unchanged at `main` `8423b6d75`. A22 is the reader side of the D4 ring consumer; this row is the reader side of the D3 kernel.

In plain words: in the repaired D3 kernel, threads wait with `signal_wait_until` on four words of their own PE's `signal_pad` and then read data that other PEs put into their buffers before updating that word. That these reads see the data delivered before the observed update is the reader side of each edge. The documentation does not name it; it holds by decision D9 (section 6) and is kept as an explicit premise of D3. The installed 3.7.2 implementation is a polling loop of `volatile` loads with no fence after it (section 10, item 3).

| Field | Value |
| --- | --- |
| Name | `d3_signal_wait_acquire` |
| Class | semantic source |
| Status | Signed by the owner on 2026-12-15 (owner list 36, item 1, the D3 sign package for [#185](https://github.com/VeriInfra-Lab/VeriTile-2/issues/185), drafted under owner list 35, S6 (a); Statement SHA-256 `932183726e1633beafdae7c04e9b8d1225cecbbc5e63ed995727e880148538af`). Registered in `VeriTile/Dist/Assumptions.lean` (`sourceOrRationale` starts with "PrimitiveSources.md §7 A23"). A premise of the D3 R rows in `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/RepairedLoweredSim.lean` ([#1534](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1534)): the eight R theorems `d3Lowered_R1_safe`, `d3Lowered_R2_implementsAll`, `d3Lowered_R3_completes`, `d3Lowered_R4_canComplete` and their `d3LoweredCaller_*` counterparts, and the two R1 witnesses `d3Lowered_R1_safe_onModel` and `d3LoweredCaller_R1_safe_onCaller`. No proof uses its content, and `#print_trust_assumptions` reports it on each of the eight R theorems. Its Statement is pinned by SHA-256 in `scripts/check_assumption_citers.py`. |
| Statement | This covers the kernel `all_to_all_v_2d_inter_node_kernel` of the repaired D3 file `all_to_all_vdev_2d_offset_inter_node_fixed.py` (patched against Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, with repair C16 of VeriTile-2 #1658; line numbers as at `732a4bb81`), launched on the cooperative grid with `profiling = false` and an explicit `grid_size`. Fix one launch and one PE `r`. The row covers four calls of `libshmem_device.signal_wait_until` that threads of `r` make on words of `r`'s own `signal_pad`, the signal updates listed with each, and the reads that a thread makes after its own wait returns. (W1) L253, every thread of CTA 0: `exchange_meta_signal`, `NVSHMEM_CMP_EQ`, `2 * world_size`. The updates are the `NVSHMEM_SIGNAL_ADD` of 1 of the `putmem_signal_nbi_warp` calls at L197 and L206 of the sending PEs, whose stores go to `r`'s `recv_splits` and `recv_offsets` ranges. The reads are those of `recv_splits` by the transpose at L255 (when `rank_in_row`) or by the `ld` at L266. (W2) L290, every thread of CTA 0: `per_node_data_signal + relay_src_node`, `NVSHMEM_CMP_GE`, `num_pid - 1`. The updates are the `signal_op` `NVSHMEM_SIGNAL_ADD` of 1 at L243 of each pushing CTA (`pid ≥ 1`) of the PE `local_rank + relay_src_node * local_world_size` (the PE of `r`'s local rank on node `relay_src_node`), after that CTA's `putmem_nbi_block` stores at L227, L234 and L235 into `r`'s `transfer_buffer`, `relay_splits` and `relay_offsets`. The reads are the `ld` at L293–L294 and the source reads of the `putmem_nbi_block` at L295 from `r`'s `transfer_buffer`. (W3) L319, every thread of every CTA: `fwd_signal + fwd_relay`, `NVSHMEM_CMP_EQ`, 1. The update is the `signal_op` `NVSHMEM_SIGNAL_SET` of 1 at L306 by CTA 0 of the relay PE `fwd_relay + node_id * local_world_size`, after that CTA's `putmem_nbi_block` stores at L295 into `r`'s forward slots (`fwd_buffer`). The reads are the source reads of the `getmem_block` at L335 from `r`'s own `fwd_buffer`. (W4) L320, every thread of every CTA: the word, condition and updates of W1. The reads are those of `recv_offsets` by the `ld` at L333. The row asserts: if a thread's wait returns after reading the value that one listed update U wrote, then every listed store of this launch that the PE issuing U delivered to `r` before U is visible to the listed reads that the same thread makes after the wait, so a read of a cell of those stores returns the value that the store wrote there. For the ADD words of W1, W2 and W4, U is the update whose add produced the value read. That is, the return of `signal_wait_until` acts as an acquire of the P2P writes delivered before the signal update it observed. Nothing is assumed about the following: whether those stores are delivered before U (the writer side: E-NV9 for the `putmem_signal_nbi_warp` calls of W1 and W4, which section 5 records as documented by E-NV9 with E-NV16, as it does the `_block` variant, and which reading 4 of A14 reads as CTA-scope `putmem_signal_nbi_block` calls; the `quiet` at L239 and L302 and the `fence` at L241 for W2 and W3; and the signed rows; by D7 a `quiet` completes only the calling thread's operations); stores delivered before an earlier update of the same word, or by a PE other than the one issuing U (for an `add`, D9 leaves these to the counting edge of the model; this row does not cover them); reads by a thread that did not run the wait itself; any other word, buffer, kernel or launch; the pinned original; `profiling = true`, the non-cooperative grid and the host default grid. |
| Source or rationale | The documentation does not name it; it holds by decision D9 (section 6) and is kept as an explicit premise of D3. NVSHMEM 3.6.5, `nvshmem_signal_wait_until` (E-NV11): it "blocks until the value contained in the signal data object, sig_addr, at the calling PE satisfies the wait condition", and "Implementations must ensure that `nvshmem_signal_wait_until` does not return before the update of the memory indicated by sig_addr is fully complete". Both sentences are about the signal word, not about other data. E-NV11 expects the word to be updated "through the signaling operations available in Section NVSHMEM_PUT_SIGNAL and Section NVSHMEM_PUT_SIGNAL_NBI"; the updates of W2 and W3 are `nvshmemx_signal_op` calls (E-NV10), which D9 reads as signal updates by its passage signed on 2026-12-15 (owner list 34, item 3; section 9), not by a sentence of the manual. The Data Consistency passage orders "a wait or test call that is followed by a read operation" of the same PE, and the Point-To-Point Synchronization section that describes the routine opens with the order of remote updates (E-NV32); neither names `nvshmem_signal_wait_until` as such a wait call, and D9 is that reading. For an `add`, D9 orders only the data delivered before the add whose result the wait read. The FAQ (E-NV21) states an intent for `nvshmem_wait_until` and `nvshmem_test` only; it names neither `signal_wait_until` nor an order of the reads after it. Implementation: the installed NVSHMEM 3.7.2 headers implement `nvshmem_signal_wait_until` (`nvshmem_defines.h` 577–581) by `nvshmemi_wait_until` (`nvshmemi_wait_until_apis.cuh` 136–155), a loop of loads through a `volatile` pointer; no fence follows the loop. The 3.8.0 release notes list "Fixed memory visibility after device-side signal waits" (E-NV25) and name no affected version. Neither the 3.6.5 nor the 3.7.2 source has a visibility call after the wait ([#1694](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1694), header comparison in [#1758](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1758)); section 10, item 3. |
| Affected kernels | D3 `all_to_all_v_2d_inter_node_kernel` (repaired file, L253, L290, L319 and L320 with the reads listed), and only it. The A22 census of #1583 lists "The D3 model (four sites of the fixed `all_to_all_vdev_2d_offset_inter_node` file)"; this row is those four sites. |
| Beyond documentation | The documentation does not name it; it holds by decision D9 (section 6). No NVSHMEM 3.6.5 sentence names `signal_wait_until` as a wait call of the Data Consistency passage (E-NV32); D9 is that reading, including its passage on `signal_op` updates. Every thread that makes a listed read ran the wait itself, so unlike A22 no block-barrier (D8) step is part of this row. The updates of W1 and W2 can come from PEs on other nodes; neither the NVLink nor the inter-node transport behaviour of the hardware was checked. |
| Event interface | None of its own. In Lean, `Assumption.d3_signal_wait_acquire` is to be an `opaque … : Prop` premise of the D3 R rows (R1–R4 of the D3 sign package; none exists yet). The front end lowers `signal_wait_until` as a `.wait` with `.shmem .acquire`, which the signed `Mode.Pairs` reading pairs with the `.shmem .release` signal update; the current D3 proofs (`SourceExactHB.lean`) take their edges from that pairing and, for `exchange_meta_signal`, from `CountingEdge`. No proof is to use the premise's content; `#print_trust_assumptions` is to report it on the R rows. |

In Lean, `Assumption.d3_signal_wait_acquire` is registered as an `opaque … : Prop`; the D3 R rows take it as a premise (listed in the Status above). Its frozen definition row comes with the D3 sign commit, as A22's came with the D4 sign commit. A23 adds no row of section 5 and moves no row between treatments.

### A24 `t08_ring_wait_acquire`

**Signed by the owner on 2026-12-17** (owner list 45 item 12, A24 sign batch #1824/#1833/#1898/#1963/#2006; drafted under [#1800](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1800), owner list 39 item 20, T08 option (b); widened to fixed `N = 4` and symbolic `2 ≤ N` model launches per owner list 42 item 8 (a), 2026-12-16; widened to include `repairedRingLaunch` per owner list 43 item 10 option (a), 2026-12-17; widened to all four T08 single-node repaired ring launches including `RingHandoffOwnRank.launchOwnRank` per owner list 45 item 12 D1 (a), 2026-12-17). A22 is the reader side of the D4 ring consumer and A23 is the reader side of the repaired D3 kernel; this row is the reader side of all four T08 single-node repaired ring launches: `VeriTile.Bench.T08.RingHandoff.launch` at fixed `N = 4` (`reach := .global`), `VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank` at fixed `N = 4` (`reach := .ownRank`, [#1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794)), `VeriTile.Bench.T08.RingHandoffN.launch` at symbolic `2 ≤ N` ([#1813](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1813)), and `VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRingLaunch` at fixed `N = 4` ([#1859](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1859), our own newly written single-CTA fused ring, not the upstream form).

In plain words: in all four T08 single-node repaired ring launches — the fixed `N = 4` `.global` model launch `RingHandoff.launch`, the fixed `N = 4` `.ownRank` model launch `RingHandoffOwnRank.launchOwnRank` (`#1794`), the symbolic `2 ≤ N` model launch `RingHandoffN.launch` (`#1813`), and the fixed `N = 4` compiled-body launch `K21RepairedRingLaunch.repairedRingLaunch` (`#1859`, whose ring agents run `compiledRingBody` via `agentProgramLocal (ringArgs r)` for our own newly written single-CTA fused ring, not the upstream form) — each ring consumer waits on its symmetric reduction flag `redFlagAddr r s` for the signal set by its ring predecessor's `putmem_signal_nbi_block`, and then runs K21 (`add_continuous_kernel` in the three model launches, or the inlined K21 add loop in `repairedRingLaunch`) to read the incoming partial sum from its reduction buffer and (at intermediate stages `1 .. N - 2`) forwards the updated buffer to the next rank. That those reads see the payload data delivered before the observed signal update is the reader side of the cross-rank edge. The repaired ring (`ring_reduce_scatter_fused_kernel` in `ring_reduce_scatter_repaired.py`, #1314) is our own newly written single-CTA fused ring, not the upstream form. Its `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` (`ring_reduce_scatter_repaired.py:77`) is the wait that `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank`, and `RingHandoffN.launch` model as `waitRedEmit`, and that `repairedRingLaunch` executes directly in `compiledRingBody`. Its per-CTA correspondence (`K21RepairedRing.compiled_run_corresponds_to_ringProg`) relates `compiledRingBody` to the fixed `N = 4` model `RingHandoffLaunch` (shared by `RingHandoff.launch` and `RingHandoffOwnRank.launchOwnRank`) only (no theorem relates it to `RingHandoffNLaunch`), while `repairedRingLaunch` (#1859) runs `compiledRingBody` directly as its ring agents. The documentation does not name this acquire guarantee; it holds by decision D9 (section 6) and is kept as an explicit premise of seven theorems across those four launches: T08 rows 180 and 181 (`RingHandoff.ring_implements_all`, `RingHandoff.ring_completes`), their fixed `N = 4` `.ownRank` companions (`RingHandoffOwnRank.ring_implements_all_ownRank`, `RingHandoffOwnRank.ring_completes_ownRank`, #1794), their symbolic-`N` counterparts (`RingHandoffN.ringN_implements_all`, `RingHandoffN.ringN_completes`, #1813), and the compiled-body launch theorem (`repairedRing_launch_correct`, #1859). The NVSHMEM 3.6.5 and 3.7.2 device wrappers poll the signal through a `volatile` pointer with no visibility call after the wait; version 3.8.0 adds a visibility operation after polling (section 10, item 3).

| Field | Value |
| --- | --- |
| Name | `t08_ring_wait_acquire` |
| Class | semantic source |
| Status | Signed by the owner on 2026-12-17 (owner list 45 item 12, A24 sign batch #1824/#1833/#1898/#1963/#2006; drafted under [#1800](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1800), owner list 39 item 20, T08 option (b); widened per owner list 42 item 8 (a), owner list 43 item 10 option (a), and owner list 45 item 12 D1 (a) to all four T08 single-node repaired ring launches; Statement SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`). Registered in `VeriTile/Dist/Assumptions.lean` (`sourceOrRationale` starts with "PrimitiveSources.md §7 A24"). A premise of seven theorems across the four launches: the two fixed `N = 4` `.global` T08 repaired-ring rows `RingHandoff.ring_implements_all` (row 180) and `RingHandoff.ring_completes` (row 181) in `bench/dist/tutorials/T08/Proofs/RingHandoff.lean` (rows 179 and 182–185 do not cite it), their fixed `N = 4` `.ownRank` companions `RingHandoffOwnRank.ring_implements_all_ownRank` and `RingHandoffOwnRank.ring_completes_ownRank` in `bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean` ([#1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794); the other five `.ownRank` theorems do not cite it), their symbolic-`N` (`2 ≤ N`) counterparts `RingHandoffN.ringN_implements_all` and `RingHandoffN.ringN_completes` in `bench/dist/tutorials/T08/Proofs/RingHandoffN.lean` ([#1813](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1813); the other five symbolic-`N` theorems do not cite it), and the compiled-body launch theorem `repairedRing_launch_correct` in `bench/dist/tutorials/T08/Proofs/K21RepairedRingProofs.lean` ([#1859](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1859)). No proof uses its content, and `#print_trust_assumptions` reports it on those seven theorems. Its Statement is pinned by SHA-256 in `scripts/check_assumption_citers.py` and `scripts/check_registry_affected_kernels.py`. |
| Statement | This covers all four T08 single-node repaired ring launches: the fixed N = 4 `.global` model launch `VeriTile.Bench.T08.RingHandoff.launch` (`bench/dist/tutorials/T08/Proofs/RingHandoffLaunch.lean`), the fixed N = 4 `.ownRank` model launch `VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank` (`bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean`, #1794, `reach := .ownRank`), the symbolic rank-count (`2 ≤ N`) model launch `VeriTile.Bench.T08.RingHandoffN.launch` (`bench/dist/tutorials/T08/Proofs/RingHandoffNLaunch.lean`, #1813; `RingHandoffN.launch` does not bound N by the GPU count of one node, and GPU runs use fixed sizes), and the fixed N = 4 compiled-body launch `VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRingLaunch` (`bench/dist/tutorials/T08/Proofs/K21RepairedRingLaunch.lean`, #1859, whose ring agents run `compiledRingBody` via `agentProgramLocal (ringArgs r)` for our own newly written single-CTA fused ring, not the upstream form), and only those four launches (K21 repaired ring, one call from cleared flags under owner decision Q6 (a)). The repaired ring (`ring_reduce_scatter_fused_kernel` in `ring_reduce_scatter_repaired.py`, #1314) is our own newly written single-CTA fused ring, not the upstream form. Its `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` (`ring_reduce_scatter_repaired.py:77`) is the wait that `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank`, and `RingHandoffN.launch` model as `waitRedEmit`, and that `repairedRingLaunch` executes directly in `compiledRingBody` as a `.shmem .acquire` wait on `redFlagAddr r s`. The per-CTA correspondence (`K21RepairedRing.compiled_run_corresponds_to_ringProg`) relates `compiledRingBody` to the fixed N = 4 model `RingHandoffLaunch` (shared by `RingHandoff.launch` and `RingHandoffOwnRank.launchOwnRank`) only, and no theorem relates it to the symbolic-N launch `RingHandoffNLaunch`; `repairedRingLaunch` (#1859) runs `compiledRingBody` directly as its ring agents. The pinned upstream source body machine-checked inside the three model launches is the 9-line K21 `add_continuous_kernel` (`bench/dist/tutorials/T08/K21.lean`, `RS:182–191` at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`), while `repairedRingLaunch` runs the inlined K21 add loop inside `compiledRingBody`. Fix `N = 4` (in `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank`, and `repairedRingLaunch`) or any `N ≥ 2` (in `RingHandoffN.launch`), one rank `r : Fin N`, one stage `k + 1 ∈ {1, …, N - 1}` (`k : Fin (N - 1)`), its segment `s = segOf r (k + 1)`, and the predecessor rank `p = fromRank r = (r + 1) % N`. In stage `k`, `ring p` initiates its peer transfer modelling `putmem_signal_nbi_block` under owner decision `cn (a)` — `ringTransfer p k` (`putEmit p k`) in `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank`, and `RingHandoffN.launch`, or `flatRingTransfer p k` (`K21RepairedRing.lean`) in `repairedRingLaunch` — whose delivery writes `r`'s two symmetric reduction cells (`redAddr r s false` and `redAddr r s true` in the three model launches; `flatRedAddr r s false` and `flatRedAddr r s true`, i.e., `flatRedAddr r s q`, in `repairedRingLaunch`) and completes by setting `redFlagAddr r s` to 1 with mode `.shmem .release`. In stage `k + 1`, `ring r` executes its `.shmem .acquire` signal wait on `redFlagAddr r s` for value 1 — `waitRedEmit r s` (`.wait (.word (redFlagAddr r s)) .eq 1 (.shmem .acquire)`) in `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank`, and `RingHandoffN.launch`, or the compiled `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` (`ring_reduce_scatter_repaired.py:77`) in `repairedRingLaunch` — followed in program order by the reduction loads of those two cells (`ringK21Seg r k` reading `redAddr r s false` and `redAddr r s true` through K21 `add_continuous_kernel` in the three model launches, or the inlined K21 loop loads of `flatRedAddr r s q` in `repairedRingLaunch`) and, for `k < N - 2`, by the source reads of the following `putmem_signal_nbi_block` (`putEmit r (k + 1)` / `ringTransfer r (k + 1)` reading `redAddr r s false` and `redAddr r s true` in the three model launches, or `flatRingTransfer r (k + 1)` reading `flatRedAddr r s q` in `repairedRingLaunch`). The row asserts: if that `.shmem .acquire` wait on `redFlagAddr r s` returns after reading the value 1 that the predecessor's transfer completion (`ringTransfer p k` or `flatRingTransfer p k`) set on `redFlagAddr r s`, then both payload stores of that transfer into `r`'s two reduction cells (`redAddr r s false`/`true` or `flatRedAddr r s false`/`true`) that were delivered to `r` before that signal update are visible to the subsequent reduction loads and source reads of the following `putmem_signal_nbi_block` (and any following reads of those cells by `ring r`), so each read returns the value delivered by that transfer. That is, the return of the `.shmem .acquire` signal wait acts as an acquire of the peer writes delivered before the signal update it observed. Nothing is assumed about the writer side (delivery of payload before the completion signal of `putmem_signal_nbi_block`, which section 5.3 records as documented by E-NV9 with E-NV16), about the local producer-to-ring handoff on `inFlagAddr r s` (CUDA GPU-scope `release`/`acquire`, D5), about same-rank stream order in a real host-driven implementation (not modelled by the fused `ring r` CTA), about repeated calls (A17/A18, #1274), about the unmodified T08 host ring driver (`RS:261–280`, which uses `cuStreamWaitValue64` with no peer payload acquire), nor about any other kernel or launch. |
| Source or rationale | The repaired ring (`ring_reduce_scatter_fused_kernel` in `ring_reduce_scatter_repaired.py`, #1314) is our own newly written single-CTA fused ring, not the upstream form. Its `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` (`ring_reduce_scatter_repaired.py:77`) is the wait that `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank` (#1794), and `RingHandoffN.launch` (#1813) model as `waitRedEmit`, and that `K21RepairedRingLaunch.repairedRingLaunch` (#1859) executes directly in `compiledRingBody` via `agentProgramLocal (ringArgs r)`. Its per-CTA correspondence (`K21RepairedRing.compiled_run_corresponds_to_ringProg`) relates `compiledRingBody` to the fixed N = 4 model `RingHandoffLaunch` (shared by `RingHandoff.launch` and `RingHandoffOwnRank.launchOwnRank`) only (no theorem relates it to `RingHandoffNLaunch`), while `repairedRingLaunch` runs `compiledRingBody` directly as its ring agents. For the NVSHMEM device signal-wait primitive (`nvshmem_signal_wait_until`), the documentation does not name payload visibility; it holds by decision D9 (section 6) and is kept as an explicit premise of T08. NVSHMEM 3.6.5, `nvshmem_signal_wait_until` (E-NV11): it "blocks until the value contained in the signal data object, sig_addr, at the calling PE satisfies the wait condition", and "Implementations must ensure that `nvshmem_signal_wait_until` does not return before the update of the memory indicated by sig_addr is fully complete". Both sentences are about the signal word, not about other data. The Data Consistency passage orders "a wait or test call that is followed by a read operation" of the same PE, and the Point-To-Point Synchronization section opens with the order of remote updates (E-NV32); neither names `nvshmem_signal_wait_until` as such a wait call, and D9 is that reading. The FAQ (E-NV21) states an intent for `nvshmem_wait_until` and `nvshmem_test` only; it names neither `signal_wait_until` nor an order of reads after it. Implementation: neither the NVSHMEM 3.6.5 nor the 3.7.2 device wrapper calls a visibility helper after polling the signal word through a `volatile` pointer; the 3.8.0 release notes list "Fixed memory visibility after device-side signal waits" (E-NV25) ([#1694](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1694), header comparison in [#1758](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1758)); section 10, item 3. |
| Affected kernels | K21 repaired ring: the fixed `N = 4` `.global` model launch (`VeriTile.Bench.T08.RingHandoff.launch`, `bench/dist/tutorials/T08/Proofs/RingHandoffLaunch.lean`, `waitRedEmit` at stages `1–3` before `ringK21Seg`), the fixed `N = 4` `.ownRank` model launch (`VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank`, `bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean`, `reach := .ownRank`, `waitRedEmit` at stages `1–3` before `ringK21Seg`, [#1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794)), the symbolic `2 ≤ N` model launch (`VeriTile.Bench.T08.RingHandoffN.launch`, `bench/dist/tutorials/T08/Proofs/RingHandoffNLaunch.lean`, `waitRedEmit` at stages `1..(N - 1)` before `ringK21Seg`, [#1813](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1813)), and the fixed `N = 4` compiled-body launch (`VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRingLaunch`, `bench/dist/tutorials/T08/Proofs/K21RepairedRingLaunch.lean`, [#1859](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1859), our own newly written single-CTA fused ring, not the upstream form; compiled `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` at `ring_reduce_scatter_repaired.py:77` on `redFlagAddr r s` before the inlined K21 loop loads of `flatRedAddr r s q` and the following `putmem_signal_nbi_block`), and only those four launches. Seven theorems take A24 as an explicit premise (census convention, [#1583](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1583), [#1800](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1800), owner list 42 item 8 (a), owner list 43 item 10 option (a), and owner list 45 item 12 D1 (a)): the fixed `N = 4` `.global` rows 180 (`RingHandoff.ring_implements_all`) and 181 (`RingHandoff.ring_completes`), their fixed `N = 4` `.ownRank` companions `RingHandoffOwnRank.ring_implements_all_ownRank` and `RingHandoffOwnRank.ring_completes_ownRank` ([#1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794)), the symbolic-`N` candidate theorems `RingHandoffN.ringN_implements_all` and `RingHandoffN.ringN_completes` ([#1813](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1813)), and the compiled-body launch candidate theorem `repairedRing_launch_correct` ([#1859](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1859)); rows 179 (`ring_gemm_reduce_scatter`) and 182–185 (`ring_can_complete_from_every_prefix`, `no_early_ring_before_counter`, `no_early_k21_before_delivery`, `stale_inFlag_allows_early_ring`), the corresponding five `.ownRank` theorems, and the corresponding five symbolic-`N` theorems do not cite it. Not affected: the unmodified T08 host ring driver (`RS:261–280`), the two-node full-mesh T08 path, K19's local GPU-scope handoff, and other kernels that rely on decision D9 without a dedicated registry row. |
| Beyond documentation | The documentation does not name it; it holds by decision D9 (section 6) and is kept as an explicit premise of all four T08 single-node repaired ring launches. No NVSHMEM 3.6.5 sentence names `signal_wait_until` as a wait call of the Data Consistency passage (E-NV32); D9 is that reading. The repaired ring (`ring_reduce_scatter_fused_kernel` in `ring_reduce_scatter_repaired.py`, #1314) is our own newly written single-CTA fused ring, not the upstream form; its `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` (`ring_reduce_scatter_repaired.py:77`) is related to `RingHandoffLaunch`'s `waitRedEmit` by a per-CTA correspondence (`K21RepairedRing.compiled_run_corresponds_to_ringProg`) for fixed `N = 4` (shared by `RingHandoff.launch` and `RingHandoffOwnRank.launchOwnRank`) only (no theorem relates it to `RingHandoffNLaunch`), while `K21RepairedRingLaunch.repairedRingLaunch` (#1859) runs `compiledRingBody` directly via `agentProgramLocal (ringArgs r)`. Each ring consumer CTA `ring r` is one agent (`num_programs = 1`, `BLOCK_SIZE = 2`, `wholeCta := true`), so no multi-agent block-barrier (D8) step sits between the wait and the reduction reads (in `repairedRingLaunch`, the two `__syncthreads()` rounds of `compiledRingBody` are single-participant CTA barriers covered under A13). Hardware NVLink behaviour was not checked. |
| Event interface | None of its own. In Lean, `Assumption.t08_ring_wait_acquire` is an `opaque … : Prop` premise `_hA24` of seven theorems across the four launches: `RingHandoff.ring_implements_all` (row 180) and `RingHandoff.ring_completes` (row 181) in `bench/dist/tutorials/T08/Proofs/RingHandoff.lean`, `RingHandoffOwnRank.ring_implements_all_ownRank` and `RingHandoffOwnRank.ring_completes_ownRank` in `bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean` (#1794), `RingHandoffN.ringN_implements_all` and `RingHandoffN.ringN_completes` in `bench/dist/tutorials/T08/Proofs/RingHandoffN.lean` (#1813), and `repairedRing_launch_correct` in `bench/dist/tutorials/T08/Proofs/K21RepairedRingProofs.lean` (#1859). As for A22 and A23, no proof step uses its content: in the three model launches, `waitRedEmit` is a `.wait` with `.shmem .acquire` that the signed `Mode.Pairs` reading pairs with the `.shmem .release` completion bump of `ringTransfer` under `.global`/`.ownRank` (`ring_drf`/`ring_hb`, `ring_drf_ownRank`/`ring_same_rank_hb_ownRank`/`ring_hop_hb_ownRank`, and `ringN_drf`/`ringN_hb`); in `repairedRingLaunch`, the compiled `signal_wait_until` is a `.wait` with `.shmem .acquire` on `redFlagAddr r s` that `Mode.Pairs` pairs with the `.shmem .release` completion (`.set 1`) of `flatRingTransfer` under `.ownRank`. The premise makes the dependency visible: `#print_trust_assumptions` reports `t08_ring_wait_acquire` on those seven theorems (and `none` on the remaining five theorems of each model launch). |

In Lean, `Assumption.t08_ring_wait_acquire` is registered as an `opaque … : Prop`; rows 180 (`ring_implements_all`) and 181 (`ring_completes`), their fixed `N = 4` `.ownRank` companions `ring_implements_all_ownRank` and `ring_completes_ownRank` (#1794), their symbolic-`N` counterparts `ringN_implements_all` and `ringN_completes` (#1813), and the compiled-body launch theorem `repairedRing_launch_correct` (#1859) take it as an explicit premise, while rows 179 and 182–185 (and their five `.ownRank` and five symbolic-`N` counterparts) do not. Its frozen definition row (`37361280…0e16`, the shared hash of opaque `Prop` assumptions) comes with the owner-signed commit, as A22's came with the D4 sign commit. A24 adds no row of section 5 and moves no row between treatments.

### A25 `fenced_nbi_delivery_before_same_pe_update`

| Field | Value |
| --- | --- |
| Name | `fenced_nbi_delivery_before_same_pe_update` |
| Class | semantic source |
| Status | Signed by the owner on 2026-12-17 (list 45 item 14, #1799, 甲). Optional. The signature covers this text and both [K6 definitions](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1799#issuecomment-7808264361), with the hashes recorded in [FenceReadingProposal.md](FenceReadingProposal.md#registry-entry-a25). Statement SHA-256 `700bea6366f4fec0d90ee257f50fe48e7d97112bc278e14e0938fe1dd1487938`. |
| Statement | An opt-in reading of a same-thread NVSHMEM sequence at the version-of-record 3.6.5. Consider a non-blocking put P, a call F to nvshmem_fence, and a later update U to a symmetric data object. For a CTA-collective put or fence, each participating thread counts as an issuer of that operation under D4 and D7. Participation must be established at the particular put and fence occurrences. If the same issuing thread posts P before F and U after F, and P and U target the same PE, then P's delivery at that PE precedes the effect of U there. This includes an update by signal_op. The ordering concerns delivery at that PE only. In the K6 model a put targets one PE and the whole transfer is delivered as a unit. F need not complete P before returning. This premise supplies no edge between issuing threads, no CTA barrier, no remote reader acquire, no ordering to another PE and no guarantee of progress. |
| Source or rationale | NVSHMEM 3.6.5, E-NV1 and E-NV3 (L-NV10) disagree. D1 remains the default. |
| Affected kernels | K6 only, two-barrier history at the elected SET (#2034). |
| Beyond documentation | E-NV1 supports this order, while E-NV3 denies it for non-blocking puts. The premise is explicit in the K6 client. It supplies no remote acquire. |
| Event interface | No new step. The transparent history predicate `VeriTile.Bench.K6FenceReading.fenced_nbi_delivery_before_same_pe_update` uses `Participates` at the CTA fence. In `completed_deliveries` the matching delivery precedes the elected SET. The earlier FP8 signal is outside this result. |

### A26 `deepep_v1_poll_loop_bounded`

| Field | Value |
| --- | --- |
| Name | `deepep_v1_poll_loop_bounded` |
| Class | semantic source |
| Status | Signed by the owner on 2026-12-26 (owner list 84 item 2; drafted under #2882, owner list 80 item 7b, restructured as a separate entry by owner list 81 item 10). Statement SHA-256 `9f41b713873f7e868e2ec264b659c57cb3f48124fb8b8eb320460d25266b384b` (pinned by `scripts/check_registry_affected_kernels.py`). |
| Statement | Poll loop, bounded. Scope: only the poll loops that the Affected kernels cell of this entry names, all in kernel code of the DeepEP version 1 port (TileScale at `9ba8a605`, directory `examples/distributed/deepseek_deepep/intranode/`); each is a `while` loop whose leave test, by its condition or by a `break`, becomes true only through a store of another agent: a block of a peer rank or of the same rank, or another warp of the same block. `N` is a parameter of the theorem that uses this entry. Each round of such a loop runs the loop body with the semantics of its statements; unlike A3, no round is merged with another and a failed round keeps its effects. A theorem that uses this entry states its conclusion only for runs in which the peer makes progress within `N` steps: at every execution of such a loop, the store that the leave test needs is read by the polling thread in one of the first `N` rounds, so that the loop leaves within `N` rounds. Runs in which some execution of such a loop has not left after `N` rounds are outside the conclusion, and for them nothing is claimed, neither a result nor a hang. That the peer makes progress within `N` steps is this restriction of the runs and is not claimed of any platform. The entry adds no atomicity, scope, order or visibility: each access of the body has the mode that the row of its primitive gives it (D5, A1, A6, A7, A11, or W1). This entry neither changes nor extends A3: A3 reads only loops with an empty body, and a loop that this entry names is not read by A3. Not covered: any loop that the Affected kernels cell does not name, and every loop whose leave test its own body makes true, such as a loop that counts tokens; its progress is proved from the loop body and is not assumed here |
| Source or rationale | Owner list 80 item 7b and owner list 81 item 10. These are the forms that A3's Affected kernels cell, by the decision of 2026-11-21, leaves to the per-agent continuation of the segment interface; A26 is that reading for them. TileScale documents no progress of a peer rank or of another warp, and no document bounds the rounds of a poll loop (forward progress, #20). The entry restricts the runs instead of assuming a platform property. |
| Affected kernels | DeepEP version 1 port, these four poll loops and no other: K25 `dispatch_main`, `DD:452–458` (peer store `DD:412–418`); K26 `cached_dispatch_main`, `DD:694–700` (peer store `DD:654–660`); K28 `combine_main`, `DC:285–287` (peer store `DC:255`) and `DC:242–265` (peers: the `warp_retired` stores `DC:350` of the reduction warps). Not covered, whose progress is proved from the loop body (owner list 80 item 7a): the token loops `DD:332`, `DD:343`, `DD:451`, `DD:601`, `DD:612`, `DD:693` and `DC:171`. K22, K23, K24 and K27 have no `while`. |
| Beyond documentation | Nothing beyond the run restriction. On a run in which the loop leaves within `N` rounds, the conclusion is about the loop itself: no round is merged with another or dropped. No document says that every run is such a run (forward progress, #20). |
| Event interface | No constructor. Each round is the events of its body statements; `N` appears only in the run restriction. |

**Claim boundary (DL-174, [#2882](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2882)).** Theorems relying on A26 (the K25, K26 and K28 poll loops named in the Affected kernels cell) hold only for runs in which the peer makes progress within `N` steps, that is, every execution of each named poll loop leaves within `N` rounds. They claim nothing for other runs, and they do not prove that the peer makes progress or that such an `N` exists on hardware. A26 supports no claim of freedom from deadlock: in a configuration where the kernel always hangs, the restricted run set is empty.

## 8. Counts

| Section | Rows | documented | named assumption | weakest | out of scope |
| --- | --- | --- | --- | --- | --- |
| 5.1 `dl.*` | 25 | 21 | 1 | 3 | 0 |
| 5.2 `dl.tma.*` | 5 | 1 | 0 | 4 | 0 |
| 5.3 `libshmem_device.*` | 86 | 49 | 0 | 12 | 25 |
| 5.4 `language_extra` | 53 | 11 | 5 | 37 | 0 |
| 5.5 TileScale, kernel side | 33 | 4 | 9 | 20 | 0 |
| 5.6 TileScale, host side | 2 | 0 | 0 | 2 | 0 |
| 5.7 Further names of the tutorials | 3 | 0 | 1 | 2 | 0 |
| 5.8 Common helpers used by K-M | 3 | 0 | 1 | 2 | 0 |
| 5.9 NVSHMEM host, on stream | 1 | 1 | 0 | 0 | 0 |
| Total | 211 | 87 | 17 | 82 | 25 |

By pattern: a 52, b 48, c 60, none 51.

Section 5.10 (signed 2026-12-12, #1362) is counted separately. It has 6 rows: 2
documented (`sync_threads`, `ws`) and 4 under A19; by pattern b 4, c 1,
none 1.

Of the 17 rows under a named assumption, 12 are under A1, one (`dl.notify`)
is under A2, one (`common_ops.barrier_on_this_grid`) is under A9, and three opt-in rows (`laneid`, `__shfl_sync_i32`, `__shfl_up_sync_i32` in §5.4; default M7 remains weakest) are under A16 (signed by the owner on 2026-12-06; registered in `Assumptions.lean`). A11 adds no row and moves no row between treatments: it qualifies the existing A1 entries for `ld` and `st` in §5.5. A12 records the two local stream handoffs in the T05 host; it adds no primitive row. A13 records a whole-CTA reading of M2 and adds no primitive row. The decision of 2026-12-03 adds the row of section 5.9 (pattern b, documented by E-NV29 and E-NV13), and A16 moves three §5.4 rows from weakest to opt-in named assumption, so the table has 211 rows: 87 documented, 17 under a named assumption, 82 weakest and 25 out of scope. A17 and A18 (signed 2026-12-08, #1274) add no row and move no row between treatments. A20 (signed 2026-12-11, #190) adds no row and moves no row between treatments. A21 and A22 (D4, #187, signed by the owner on 2026-12-13) add no row and move no row between treatments. A19 (signed 2026-12-12, #1362) treats only the four section 5.10 rows above.

Before the decisions of 2026-11-12 the table had 202 rows: 79 documented, 19
under a named assumption, 79 weakest and 25 out of scope. Seven rows moved
from A1 to `documented` (D5): `wait`, `ld_vector` and `st_vector` of 5.1, and
`ld`, `st`, `ld_vector` and `st_vector` of 5.4. Three rows are new (5.7). No
other existing row changed its treatment. S6.8 adds two weakest fence rows
to 5.5, with no assumption added or removed. K-M adds three weakest rows in 5.8 and extends only A1’s affected-kernel list; existing treatments and assumption statements are unchanged.

The six entries registered on 2026-11-13 (A3 to A8) added no row and moved no
row from one treatment to another. Five rows kept their treatment and name an
entry or a reading in their note: `__syncthreads` of 5.4 (`documented`; A5 at
first, D8 since 2026-11-21), `ld` (A1; A7), `wait_ne` and `wait_ge` (A1; A6
and A10) of 5.5, and `common_ops.barrier_all_intra_node_atomic_cas_block` of
5.8 (W4; A3, D8, A8). A3, A4 and A8 are the treatment of no row: A3 is about a
loop and not a primitive, A4 about a base TileLang name that has no row
(section 2), and A8 about the platform.

The decisions of 2026-11-21 move one row: `common_ops.barrier_on_this_grid`
of 5.8 goes from `weakest (W4)` to `named assumption (A9)`. Before them the
table had 86 documented rows, 13 under a named assumption, 86 weakest and 25
out of scope; now it has 86, 14, 85 and 25. No other row changes its
treatment, no row is added, and the enumeration of section 2 still has 210
names. A5 and A10 are the treatment of no row: A5 is about base TileLang
names without a row, and A10 says how the rows of 5.5 read the port.

## 9. Decisions of 2026-11-12

The user decided the open questions of the first draft on 2026-11-12. Each
item names where this document applies the decision.

1. **A1 is split.** The reading of `gpu`, `sys`, `acquire` and `release`,
   which the Triton-distributed documentation defines in prose, is part of the
   semantics and counts as documented (D5). What no document states stays a
   registered named assumption in a narrower form (A1, section 7).
2. **A2 is accepted** as a registered named assumption (section 7).
3. **Docstrings** in the pinned source count as front-end documentation of
   lower rank (section 1). The rows that rest on one say so.
4. **Extent.** `set_signal` and `wait_eq` of `triton_dist.kernels.common_ops`
   and base Triton `tl.atomic_add` with `sem` and `scope` get rows (section
   5.7). The other names outside the modules of the ticket stay out until a
   kernel in scope uses them (section 2).
5. **NVSHMEM version.** The version of record is 3.6.5, the one on the GPU
   node; the original reading used `latest` 3.8.0, and S6.8 directly
   checks the frozen 3.6.5 archive. A proof may rely only on
   guarantees that already hold in 3.6.5 (section 1, D7).
6. **`dl.wait`.** Its comparison is the intersection of both readings (I4,
   D6).
7. **Contradiction in the Triton-distributed documentation.** It is resolved
   by the definition and is not reported upstream (D3).
8. **`out of scope`** is an accepted fourth label (section 1).
9. **TileScale `_specialized` variants.** No named assumption is introduced
   for them; the targets are the `_overlapped` variants. `volatile` and `weak`
   semantics, the multimem signals and `T.atomic_add(dst_pe=)` keep the
   weakest semantics, so `example_allgather_gemm_specialized.py`,
   `example_gemm_ar_specialized.py` and `example_gemm_rs_specialized.py`
   cannot be proved under this table.
10. **Undocumented CUDA helpers outside the tutorials.** They are decided when
    a kernel in scope needs one. Until then W1 and W2 apply. For reference,
    the search under `kernels/nvidia/` finds `ld_acquire` 19 times, `ld_b32`
    11, `membar` 11, `multimem_st_b64` 9, `load_v4_u32` 6,
    `atomic_add_per_warp` 5 and `multimem_ld_reduce_v4` 4.

### Decisions of 2026-11-13

The user decided these on 2026-11-13 (comment of that day on ticket #37).
Each item names where this document applies the decision. Several were
refined on 2026-11-21 (next subsection).

1. **The event interface is signed as drafted** (`EventSpec.lean`, ten
   choices, each as drafted). Two of them bear on this table. There are two
   atomic families, CUDA atomics and NVSHMEM routines, and accesses of
   different families to one cell conflict when one of them writes
   (E-NV12). How far NVSHMEM visibility
   reaches is a parameter of the edge relation (`ShmemReach`: `global` or
   `ownRank`): the 3.6.5 manual states both readings in different places
   (section 10, item 4), so neither is fixed. D2 is therefore not weakened in
   this table, and each kernel theorem states the reach it needs.
2. **Spin wait.** A loop with an empty body whose condition re-reads memory
   until a comparison holds is one blocking event; a spin on a
   compare-and-swap is a wait and the swap in the same step (A3).
3. **Group barrier.** `T.sync_threads(id, count)` is a barrier of `count`
   threads (A4).
4. **Block barrier.** A block barrier orders every thread's accesses before
   it ahead of every thread's accesses after it (A5).
5. **Waits of the DeepEP port.** `T.wait_ge` and `T.wait_ne` at `9ba8a605`
   take the scope and order that the documentation at `71e7145` gives as
   defaults (A6).
6. **`volatile` loads of the DeepEP port.** In that port only they are
   relaxed atomic loads at the scope given (A7). Everywhere else item 9 of
   the list above stands.
7. **Native atomics between GPUs.** A system-scope atomic on memory of
   another GPU is atomic where the P2P native-atomic attribute is 1; the
   attribute is assumed, and a GPU run records it (A8). This replaces the
   former open item on cross-GPU atomic support.
8. **Left open by the same comment:** `dl.wait` on a word that an NVSHMEM
   signal writes (section 10, item 6), and whether the docstring of the grid
   barrier is a documented rendezvous (decided on 2026-11-21: A9).

### Decisions of 2026-11-21

The user decided these on 2026-11-21. Items 3 to 10 answer the points that
came up while the readings of 2026-11-13 were applied (section 6, I7 to I11);
item 11 answers an older open item.

1. **Clause (d) of A1 is confirmed.** The `sem` and `scope` strings of base
   Triton's `tl.atomic_add` have the meaning of the strings of the same name
   in `language_extra`; tutorial 08 uses `release` and `gpu`. The statement
   of A1 is unchanged and the row of section 5.7 stays under A1. The former
   open item on base Triton strings is closed.
2. **The DeepEP-like kernel files of Triton-distributed are no longer proof
   targets.** The files `ep_a2a*`, `ep_all2all_fused` and `low_latency_*`
   under `kernels/` are no longer proof targets, since the DeepEP target is
   the TileScale version 1 port; `tl.load(volatile=True)` of base Triton,
   which those files use, therefore stays a parse failure and gets no row.
   Read at the pin on 2026-11-21: the docstring line of the parameter
   (`TR:python/triton/language/core.py`, line 2112) explains it by an option
   of PTX, so by the rule on docstrings of section 1 it gives nothing, and it
   is not quoted. Outside the files named, the call occurs in
   `TD:python/triton_dist/kernels/nvidia/memory_ops.py`, lines 310 and 317
   (`copy_1d_tilewise_kernel`), and in two test files. That function is
   called from the files named, from the host function `copy_tensor` of
   `memory_ops.py` (line 483), whose only callers are in
   `layers/nvidia/ep_a2a_fused_layer.py`, and from
   `kernels/nvidia/gemm_allreduce.py`, line 604, which the map defers. No
   tutorial 01 to 08 and none of `CO`, `RS` and
   `kernels/nvidia/allgather_gemm.py` contains the call (text search).
3. **Group and warp barriers order memory.** A group barrier
   `T.sync_threads(id, count)` and `T.sync_warp` order the accesses of the
   threads that take part, before and after: the threads of that group,
   respectively of that warp (A5, clauses (b) and (c); I8). A4 stays the
   rendezvous. A5 was renamed.
4. **`volatile` loads of the port.** The 2026-11-21 choice kept A7 and
   targeted a variant with `scope="sys"` on all four loads. Owner list 40
   item 7 (2026-12-16, #1798) supersedes the defect classification and
   upstream-report instruction. Both scopes select the same volatile
   instruction. A7 stays unchanged and the conditional conflict remains
   a source-model limitation (I9, ML2).
5. **Spin forms of the port.** They are not covered by A3 and are left to the
   per-agent continuation (A3, field "Affected kernels"; I11).
6. **Wait-and-swap.** The compare-and-swap spin is mapped to a `wait` and a
   `set` write that S2.6 and S4.1 fire as one step. No constructor is added
   to the event interface (A3, field "Event interface").
7. **K15 under A8.** K15 is kept as proved under A8. It is not claimed on a
   platform that selects it. The point is revisited when a run records the
   attribute (I10; section 10, item 7).
8. **Fence after a block barrier.** D7 stays as written (I7).
9. **The CUDA Programming Guide is admitted as a source** for the CUDA C++
   constructs that the front ends expose, above PTX and within the limit of
   section 1. Its sentence that `__syncthreads*()` "provide memory ordering
   among participating threads" is evidence (CU-PG, E-CU7). `__syncthreads`
   has a documented reading for its memory order (D8), and A5 keeps only what
   that sentence does not cover: `T.sync_threads()` where its documentation
   does not tie it to `__syncthreads`, and the group and warp barriers of
   item 3.
10. **The port is read by the rows at `71e7145`.** A call of the port at
    `9ba8a605` is read by the documentation row of the same name at `71e7145`
    where the signatures fit; where they differ, for the waits and their
    `peer` argument, the entry says what is assumed (A10).
11. **Grid barrier.** `barrier_on_this_grid`, through either of its two
    callees, is a rendezvous of all thread blocks of one kernel launch, and
    every access of every block before it is ordered before every access of
    every block after it, for a kernel launched as a cooperative grid (A9).
    The row of section 5.8 moves from weakest to named assumption, and the
    open item on the grid-barrier docstrings is closed.

### Decisions of 2026-11-23

1. **Tutorial 07.** The original kernel waits with CUDA-family `dl.wait(..., "gpu", "acquire")` on a word written by an NVSHMEM put-with-signal. D5 and E-NV12 give a conflict and undefined behaviour. The proof target is a repaired variant whose signal write and wait belong to one family. The original defect is a finding for upstream near project end. Section 10 items 2 and 6 retain the evidence. [Decision on #489](https://github.com/VeriInfra-Lab/VeriTile-2/issues/489)
2. **Whole-block barriers.** The three `T.sync_threads()` calls in the DeepEP port stay under A5. A10 keeps its current scope.
3. **Warp barriers.** `T.sync_warp` remains under A5 at both TileScale commits until a target at `71e7145` depends on it.
4. **Grid-barrier coverage.** A9 covers the wrapper only. When writing the K-M launch contract, trace the direct calls at `moe_utils.py:258,291`. Extend A9 only if a K-M target reaches one.
5. **Cooperative launch.** “Launched as a cooperative grid” becomes a launch precondition of the K-M launch contract, not a hypothesis repeated per theorem. [Four decisions on #467](https://github.com/VeriInfra-Lab/VeriTile-2/issues/467)

### Decisions of 2026-12-01 (#55, happens-before round)

The user decided these on #55. They change the definitions under the signed
`SyncEdge.hb_of_readsFrom` and `CountingEdge.hb`, which are re-signed before the
frozen tables change. Tests: `tests/lean/dist/HBRound.lean`, `tests/lean/dist/LitC03.lean`.

1. **R1. Barrier counters are ordered by `RoundEdge` alone.** A phase or
   rendezvous counter (M2) is a barrier object. `ReadsFrom` and `CountingEdge`
   exclude it by its kind (`Counter.IsBarrier`), so a waiter whose threshold is
   an earlier round gets no edge from a later round's arrivals, and a phase or
   rendezvous counter without a roster has no edge at all. D8 and M2 promise
   the order of one round only. `JudgmentVariants` states its completion
   example for every non-barrier counter (`¬ c.IsBarrier`) rather than for word
   counters only (user decision Q3 (a), 2026-12-01).
2. **D4. Widened counting edge.** A satisfied `ge`, `eq` or `gt` wait counts
   every release add after the counter's last non-add write: only the
   occurrences between the release and the wait must be add-only. `ne`, `le`
   and `lt` waits are not counted.
   - **On counters written only by CUDA atomics** this changes no `HB`,
     `DataRace` or `DRF` fact: every counting edge is also a reads-from edge
     with `SyncEdge` at the same positions (`HBRound.onlyAdds_extends`,
     `HBRound.counting_sub_readsFrom`, both stated for histories without
     shmem-mode counter writes). There the narrowing to `ge`, `eq` and `gt` at
     the `HB` level is withdrawn (user decision Q2 (a), 2026-12-01): any
     acquire wait synchronizes with the head of the release sequence
     (`CountingNegatives.releaseSequence_hb`).
   - **On counters with shmem-mode adds** (NVSHMEM signals, delivery counts)
     the release sequence ends at the first shmem add (item 3), so the counting
     edge is the only multi-producer edge and its restriction to `ge`, `eq` and
     `gt` acts at the `HB` level (`HBRound.shmem_outside_readsFrom`,
     `HBRound.shmem_nonGe_no_hb`).
   - The `CountingEdge` disjunct stays, so that `DirectHB` and the signed
     `CountingEdge.hb` keep their form.
3. **D5. Release sequences.** The reading of the CUDA C++ memory model (CU-MM),
   whose atomics have the semantics of `cuda::std::atomic` (E-CU4), includes the
   C++20 release sequence as defined after P0982R1. Paraphrase (no evidence
   entry quotes the standard's clause): the release sequence headed by a
   release operation A on an atomic object M is the longest contiguous part of
   the modification order of M that begins with A and continues only with
   atomic read-modify-write operations; an acquire that reads a value written
   in it synchronizes with A. In the model the modification order of a
   counter is the order of its writes in the history (`ReadsFrom`):
   - a member is a CUDA atomic read-modify-write: an `update` access of a word
     in a CUDA atomic mode (`.atomic`), or a CUDA atomic `add` to a counter (a
     bump or the completion signal of a transfer);
   - a store, a `set`, a plain access, a plain `add` and every shmem-mode
     write end the sequence, on a word and on a delivery counter alike
     (`HBRound.store_ends`, `plain_rmw_ends`, `delivered_set_ends`,
     `shmem_outside_readsFrom`). User decision Q1 (b), 2026-12-01: release
     sequences contain CUDA atomics only, because the NVSHMEM documentation
     gives no basis for them, and the #47 precedent is a counting argument, not
     a release-sequence argument;
   - the head and the acquire keep the scope condition of `SyncEdge`; the
     read-modify-writes inside the sequence carry no scope condition.

   Consequences: an acquire wait synchronizes with the head whatever it
   compares. The former `nonGe_no_hb` (no `HB` from the earlier of two release
   adds to a `ne`, `le` or `lt` wait) is false under D5; it is replaced by
   `nonGe_no_counting` (no counting edge) and `releaseSequence_hb`. On
   CUDA-atomic counters the counting edge is subsumed (item 2). A reachable
   instance: `FetchAddObservation.three_adds_release_sequence` (three CTAs
   fetch-add one word; the third add reads from the sequence headed by the
   first, through the second).
4. **F2. LIT-c03 is outside DRF's accepted scope.** A blocking put, `fence`,
   then a put-with-signal: the step relation delivers the first put before the
   second (D1, D7), but no `HB` edge links the two deliveries, so a reader that
   waits on the signal and loads the first put's data races with its delivery.
   `LitC03.c03_reachable_race` shows the history is reachable and a
   `DataRace`. A kernel that relies on this order is rejected by DRF although
   the documented value is the payload.
   - **General fact.** In this model the upstream idiom "transfer, `fence`,
     signal, read" is always a data race, whether the transfer is blocking or
     not and whether the signal is a put-with-signal, a `signal_op` or a
     release store. The completion of a put only adds to its issuer's private
     delivery count (M1). `LitC03.delivery_no_edge` and
     `LitC03.delivery_unordered` prove that the delivery then starts no `HB`
     edge at all, for every history in which no occurrence after the delivery
     acquires that count (no later `quiet`, which the idiom does not contain;
     #819 Decision A orders a delivery before a later synchronization only
     through such a `quiet`, by an agent of the issuer's PE) and no later PE-barrier (rendezvous) wait (M6,
     #1091: a PE-barrier return is ordered after the issuer's own earlier
     deliveries; CTA phase counters and `__syncthreads` give no such edge),
     so every later access to the destination by another agent races with it. LIT-c03 is one instance. With a non-blocking
     put the idiom is moreover undefined behaviour under D1 (LIT-c05);
     Tutorial 04's K6 and the MoE cross-node all-to-all have that form, to be
     recorded in the target-conclusion ledger.
   - **Fence callers in the census.** `documents/census/MinimalSyntax.md` lists
     four callers of `libshmem_device.fence` (Triton-distributed kernels 9, 21,
     65 and 70); none calls a blocking put (`putmem_block`,
     `putmem_signal_block`), and kernel 9's `getmem_block` is a get. The census
     scans the target files and does not follow imports.
   - **Fence callers outside the census: two sets, each with its method.**
     The user's count is "the NVIDIA side, by text search: ten callers in
     total" (set B). None of the ten is called by a current target: no
     target file calls them. At the pin, `dispatch_kernel_v2` and
     `combine_kernel_v2` are launched from
     `python/triton_dist/layers/nvidia/ep_ll_a2a_layer.py:129` and `:221`.
     Five are launched only inside their own modules: both `ep_a2a.py`
     functions (lines 847 and 936), `ep_all2all_fused.py`'s
     `kernel_get_ag_splits_and_recv_offset` (2023), `all_to_all_kernel` in
     `low_latency_all_to_all.py` (227) and `kernel_pre_attn_qkv_pack_a2a`
     (654). The three fused `tile_kernel_*` functions are not launched
     themselves: the mega kernels of `ep_all2all_fused.py` call them (lines
     918, 955, 1219 and 1545), and those mega kernels are launched from
     `python/triton_dist/layers/nvidia/ep_a2a_fused_layer.py:682`, `:909` and
     `:971`. Tutorial 04's `all_to_all_kernel` is a
     different function of the same name. The current
     `scripts/census/targets.tsv` lists none of these files: commit
     `4d8ac92ea` removed `ep_a2a.py`, `ep_all2all_fused.py`,
     `low_latency_all_to_all.py` and `low_latency_all_to_all_v2.py`, and
     `ulysses_sp_dispatch.py` and the layer modules were never listed.
   - **Set A, by following imports** (independent sign-off review of #838;
     method: every `import` of every Triton-distributed target file at
     `7908e4ea`, transitively, including the parent-package `__init__.py` that
     Python runs on import). Explicit imports reach no other caller; the
     package `__init__`s reach nine, counting a function that reaches a fence
     through a callee in the same file (seven calling it directly).

     | # | Function (under `python/triton_dist/kernels/`) | Fence | Reached through |
     | --- | --- | --- | --- |
     | 1 | `nvidia/low_latency_all_to_all.py` `all_to_all_kernel` | 105 | `nvidia/__init__.py:37` |
     | 2 | `nvidia/low_latency_all_to_all_v2.py` `dispatch_kernel_v2` | 290 | `nvidia/__init__.py:45` |
     | 3 | same file, `combine_kernel_v2` | 452 | same |
     | 4 | `nvidia/ulysses_sp_dispatch.py` `kernel_pre_attn_qkv_pack_a2a` | 143 | `nvidia/__init__.py:46` |
     | 5 | `amd/ep_all2all_fused.py` `tile_kernel_dispatch_token_intra_node` | 221 | `common_ops.py:140` (`is_hip()`) → `amd/__init__.py:64` (a `try` import) |
     | 6 | same file, `tile_kernel_moe_grouped_gemm_nk_const` | 321 | same |
     | 7 | same file, `mega_kernel_dispatch_token_moe_grouped_gemm` | through a callee (402, 421) | same |
     | 8 | same file, `mega_kernel_moe_grouped_gemm_combine_token` | through a callee (1130) | same |
     | 9 | `amd/low_latency_all_to_all.py` `all_to_all_kernel` | 122 | `amd/__init__.py:34` |

     On a CUDA host only rows 1 to 4 are imported; they call the fence after
     non-blocking puts (D1). Rows 5 to 9 were not classified.
   - **Set B, the NVIDIA side, by text search: ten callers in total** (method:
     search the pinned tree for `libshmem_device.fence` under
     `python/triton_dist/kernels/nvidia/`, take the enclosing
     `triton_dist.jit` function, and leave out the two census callers in that
     directory, `all_to_all_vdev_2d_offset_inter_node.py` (kernel 9) and
     `allreduce.py` (kernel 21); without that exclusion the search gives 12).
     Six of them are reached by no target's
     imports: `ep_a2a.py` is imported by the layer modules
     `python/triton_dist/layers/nvidia/ep_a2a_layer.py:32` and
     `ep_a2a_fused_layer.py:34`, and `ep_all2all_fused.py` by
     `ep_a2a_fused_layer.py:42`. The other four are rows 1 to 4 of set A. The
     129–143 finding below is in `kernels/nvidia/ep_all2all_fused.py`, which
     only set B contains.

     | Function (under `python/triton_dist/kernels/nvidia/`) | Fence | What precedes and follows it | In set A |
     | --- | --- | --- | --- |
     | `ep_a2a.py:79` `kernel_dispatch_token` | 138 | non-blocking puts (124, 129); `signal_op` (141) | no |
     | `ep_a2a.py:382` `kernel_get_ag_splits_and_recv_offset` | 446 | `putmem_nbi_block` (445); `putmem_signal_nbi_block` (447) | no |
     | `ep_all2all_fused.py:73` `tile_kernel_dispatch_token_intra_node` | 142 | blocking `putmem_warp` (129, 135); `signal_op` (143) | no |
     | `ep_all2all_fused.py:168` `tile_kernel_dispatch_token_intra_node_two_stage` | 254 | blocking `putmem_warp` (240, 250); a `sys` release store of the index (255) | no |
     | `ep_all2all_fused.py:406` `tile_kernel_scatter_token_intra_node` | 476 | stores through `dl.symm_at`, no transfer; a `sys` release store (477) | no |
     | `ep_all2all_fused.py:1641` `kernel_get_ag_splits_and_recv_offset` | 1714 | `putmem_nbi_block` (1705, 1708); `putmem_signal_nbi_block` (1715) | no |
     | `low_latency_all_to_all.py:36` `all_to_all_kernel` | 105 | non-blocking puts (81, 87, 95); `signal_op` (108) | row 1 |
     | `low_latency_all_to_all_v2.py:156` `dispatch_kernel_v2` | 290 | `putmem_nbi_warp` (273); `putmem_signal_nbi_block` (308) | row 2 |
     | `low_latency_all_to_all_v2.py:360` `combine_kernel_v2` | 452 | `putmem_nbi_warp` (439); `signal_op` (455) | row 3 |
     | `ulysses_sp_dispatch.py:39` `kernel_pre_attn_qkv_pack_a2a` | 143 | `putmem_nbi_block` (119, 128, 136); `signal_op` (145) | row 4 |

     The same search on the AMD side finds the AMD copies (set A rows 5 to 9).
     The CUDA `ep_all2all_fused.py` mega kernels
     reach set B's fused functions through callees (lines 918, 955, 1219,
     1545). TileScale `9ba8a605` binds an NVSHMEM fence
     as `T.fence()` in `examples/distributed/example_all_to_all.py`,
     `example_pre_attn_all2all.py`, `example_pre_attn_all2all_transpose.py` and
     `example_post_attn_all2all_transpose.py`, which are not targets. These were
     not classified further.
   - **Finding, not a target.** `ep_all2all_fused.py` lines 129–143: every
     warp does a blocking put; only the last-arriving warp issues fence and
     signal_op; the reader waits with CUDA `ld_acquire(gpu)` on a word written
     by NVSHMEM (LIT-b07). The other warps' puts are not the fencing lane's
     operations, so a delivery-order edge for fenced puts (F1) would not order
     them either. The code is no longer a proof target of this project (commit
     4d8ac92ea); still used in the pinned upstream code, where it is the
     default path (line 955; `num_tail_sms` defaults to 0). Line 918 calls the
     two-stage variant (240–255), which fences per warp and signals with a
     release store. It is recorded as a finding for upstream and not proved.
   - **Route.** A delivery-order edge for fenced blocking puts (F1) is the
     route if a target needs it; it would revise the `shmem.fence` row of
     `TritonDistSubset.md` and M1.

### Decisions of 2026-12-14 (owner list 23, item 17; #1583)

1. **`signal_wait_until` is an L-NV5 wait call (D9).** The owner chose option
   (d) of the payload-acquire question, after the census of #1583: the order
   of the payload reads after `signal_wait_until` is the documented reading D9
   of section 6, with the evidence item E-NV32, and not a named assumption. No
   signed row is re-signed and no row of section 5 moves between treatments.
   A22 keeps its signed Statement and stays an explicit premise of the D4 ring
   consumer; its other fields name D9. Section 10, item 3 records the
   implementation side. The CUDA stream wait of tutorial 08 is not covered.

### Decisions of 2026-12-15 (owner list 34)

1. **`signal_op` updates are signal updates under D9 (item 3).** The owner signed one added passage of D9: updates of the
   signal word by `nvshmemx_signal_op`, `set` or `add`, are read as signal
   updates, and for an `add` D9 orders only the data delivered before the add
   whose result the wait read; the earlier adds are followed through the
   counting edge of the model. The signed K6 rows already used this reading
   (the repaired K6 of tutorial 04 signals with `signal_op`). No Statement
   changes and no row is re-signed. The E-NV11 quotation now ends with the
   two sections it names, as on the 3.6.5 page. SHA-256 of the D9 text (one
   line, without the list marker `- ` and without a trailing newline): before
   `b164c3ecd26e4a3a81ebeace2f29c115a76c2fa4c463b86b94b8ff1c3b077c2f`, after
   `cff42e61b4c3a871b32798532185d4b088cb07e72af0a3e0b48f9b3a7f3fb79a`.

## 10. Still open

These points came up while the decisions were applied. Item 3 records the
claim boundary adopted for [#1694](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1694).
Item 5 is bounded by [VersionTable.md](VersionTable.md) (#1696). Item 1 is
withdrawn: F22 is no longer a finding (owner list 41 item 9). Item 7 is decided and
stays listed as a point to revisit.

1. **Closed on 2026-12-16.** The four offset loads of K25 and K26 are
   covered by ML2 (I9, #1798). F22 is withdrawn from all finding counts
   and reports. No upstream report is planned and nobody was contacted.
2. **Tutorial 07 and the host signals (decided 2026-11-23).** `common_ops.set_signal` has the
   weakest semantics, so it races with the `dl.wait` of the kernel (I6).
   The original is recorded as unprovable. The repaired variant must also provide matching host and device signal operations, including the host-side `set_signal` of LIT-b08. [Extension accepted on 2026-11-24](https://github.com/VeriInfra-Lab/VeriTile-2/issues/489#issuecomment-7121319895) No new guarantee is given to the host helper. In addition, the calls in tutorials 06
   and 07 do not match the definitions at the pin (E-TD17); this was read, not
   run.
3. **Contract versus implementation.** The frozen manual now directly
   establishes E-NV11's signal-wait contract, and D9 reads the loads after the
   wait (decision of 2026-12-14). The 3.8.0 release notes report a later
   implementation fix, "Fixed memory visibility after device-side signal
   waits" (E-NV25), and name no affected version. The installed NVSHMEM 3.7.2
   headers implement `nvshmem_signal_wait_until` as a polling loop of
   `volatile` loads with no fence after it (A22, Source or rationale).
   Neither the 3.6.5 nor the 3.7.2 source has a visibility call after the
   wait ([#1694](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1694), header comparison in [#1758](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1758)). Every proof that reads payload data
   after a `signal_wait_until` rests on the documented contract, not on that
   implementation: the signed rows of T03 (K3, K4), T04 (K6) and T07 (K17,
   K18) under D9, the D4 ring consumer under A22, the D3 model under D9 (A23 is an explicit premise of the D3 R rows, #1534), and the V3.7 model.

   **Device headers (checked 2026-12-14).** The SHA-256 of NVIDIA's
   [3.6.5 Linux x86-64 CUDA 12 archive](https://developer.download.nvidia.com/compute/nvshmem/redist/libnvshmem/linux-x86_64/libnvshmem-linux-x86_64-3.6.5_cuda12-archive.tar.xz)
   matches the [release manifest](https://developer.download.nvidia.com/compute/nvshmem/redist/redistrib_3.6.5.json)
   (`959048a8900048fd79a7f91d23cce9695b30309e6a5dcb3944ddcf16c66b643d`).
   The two files below match the linked sources byte for byte. Paths are
   relative to the archive root.

   - [`include/device/nvshmem_defines.h`, lines 585–589](https://github.com/NVIDIA/nvshmem/blob/6e53a40d9db16df170b3b0057e94c340d72f77eb/src/include/device/nvshmem_defines.h#L585-L589),
     SHA-256 `3bb670054b09b64b6871a72a145197bfbbfd2687aad3a87c9f552156700ba8b4`.
     `nvshmem_signal_wait_until` calls the 64-bit wait helper and returns
     the signal value. The [ordinary typed wait at lines 569–578](https://github.com/NVIDIA/nvshmem/blob/6e53a40d9db16df170b3b0057e94c340d72f77eb/src/include/device/nvshmem_defines.h#L569-L578)
     already calls the visibility helper after polling.
   - [`include/non_abi/device/wait/nvshmemi_wait_until_apis.cuh`, lines 137–155](https://github.com/NVIDIA/nvshmem/blob/6e53a40d9db16df170b3b0057e94c340d72f77eb/src/include/non_abi/device/wait/nvshmemi_wait_until_apis.cuh#L137-L155),
     SHA-256 `8d28de9c2b74bc0f9c337f2ec9676d840a7ba4d2a7368da4157a9bd2ad32d80d`.
     The helper dispatches by comparison. The [EQ loop at lines 94–105](https://github.com/NVIDIA/nvshmem/blob/6e53a40d9db16df170b3b0057e94c340d72f77eb/src/include/non_abi/device/wait/nvshmemi_wait_until_apis.cuh#L94-L105)
     polls through a volatile pointer. The signal path has no fence after the loop.

   The [3.7.2 wrapper](https://github.com/NVIDIA/nvshmem/blob/3f4c6d81225f45f9c42ed9af09bdb3c61eb356d4/src/include/device/nvshmem_defines.h#L577-L581)
   has the same body. The [3.8.0 wrapper](https://github.com/NVIDIA/nvshmem/blob/270759e5481b16ef5a71930e1d9b8df184cd7072/src/include/device/nvshmem_defines.h#L582-L587)
   inserts a [visibility helper](https://github.com/NVIDIA/nvshmem/blob/270759e5481b16ef5a71930e1d9b8df184cd7072/src/include/non_abi/device/pt-to-pt/transfer_device.cuh.in#L85-L94)
   before returning. It executes a device fence and requests target consistency
   when job connectivity exceeds `NVSHMEMI_JOB_GPU_PROXY`.

   The [batch runner](../../scripts/gpurun/run.py) saves the
   [package version](../../scripts/gpurun/env.py) in `env.json` as
   `versions.nvshmem_library` (nullable). This records installed package
   metadata. It does not identify the linked device code or loaded binary.

   **Applicability to a project run: cannot tell.** The 3.6.5 and 3.7.2 device
   signal-wait wrappers lack the post-wait visibility call present in 3.8.0.
   Payload proofs rely on the 3.6.5 manual as read under D9, with A22 explicit
   for D4. We make no claim that a particular NVSHMEM binary implements that
   contract. In the four-GPU T03 comparison pair
   (`signal-wait-nvshmem-365-002` at `b6db17306`, #2028, and
   `signal-wait-nvshmem-380-002` at `fa3a2be0b`, #2193;
   [report](../../experiments/interp_gpu/reports/signal-wait-nvshmem-380-002.md)),
   no failure was observed on either version (all 6 tests equal on all 4 ranks
   and all 48 tensors byte-identical), with no class change (`undocumented
   reliance` for 3.6.5); upstream Triton-distributed `7908e4ea9` pins
   `nvidia-nvshmem-cu12==3.6.5` in `python/setup.py` and the 3.8.0 environment
   was built editable with `--no-deps`, so the 3.8.0 run is a library-swap
   comparison rather than an upstream-supported configuration.
4. **Global visibility: conflict within 3.6.5.** The two readings are (a)
   retain D2's NVLink-only exception from the manual, or (b) weaken visibility
   to source/destination only following the release limitation. The following
   are quotations of 3.6.5 passages, not a decision:

   | Passage | What the 3.6.5 source says |
   | --- | --- |
   | [Ordering, quiet](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html#nvshmem-quiet) (E-NV2) | "On systems with only NVLink, all operations on symmetric data objects are guaranteed to be complete and visible to all PEs when nvshmem_quiet returns. On systems with both NVLink and InfiniBand, visibility is only guaranteed at the destination PE." |
   | [Collectives, barrier](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/collectives.html#nvshmem-barrier) (E-NV13) | "nvshmem_barrier ensures that all previously issued stores and remote memory updates, including AMOs and RMA operations, done by any of the PEs in the active set are complete before returning. On systems with only NVLink, updates are globally visible, whereas on systems with both NVLink and InfiniBand, NVSHMEM only guarantees that updates to the memory of a given PE are visible to that PE." |
   | [Memory Model, Visibility Guarantees](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/mem-model.html#visibility-guarantees) (E-NV15) | "On systems with both NVLink and InfiniBand, the NVSHMEM synchronization operations including nvshmem_barrier, nvshmem_barrier_all, nvshmem_quiet, nvshmem_wait_until_*, and nvshmem_test_* only guarantee visibility of updates to the local PE’s symmetric objects. However, on systems with only NVLink, these operations guarantee global visibility of updates to symmetric objects." |
   | [Using NVSHMEM, Data Consistency](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/using.html#data-consistency) (E-NV27) | "When updates performed by a PE must be ordered or made visible to PEs other than the target PE, use the nvshmem_quiet operation." |
   | [3.6.5 release Limitations](https://github.com/NVIDIA/nvshmem/releases/tag/v3.6.5-0) (E-NV26) | "`nvshmem_barrier*`, `nvshmem_quiet`, and `nvshmem_wait_until` only ensure ordering and visibility between the source and destination PEs. They *do not* ensure global ordering and visibility." |
   | [Ordering, fence Notes](https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html#nvshmem-fence) (E-NV1; unchanged in latest) | "nvshmem_quiet guarantees completion of all operations on symmetric data objects which makes the updates visible to all other PEs." |

   The user still chooses whether to weaken D2. On 2026-11-13 the user fixed
   neither reading in the event interface: the reach is a parameter, and each
   kernel theorem states the reach it needs (section 9). The project's
   topology was not checked, and the stronger reading is not silently made
   universal.

   **[DL-22](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1699) kept open by the owner (list 38, option 甲).**
   Under reading (a), global visibility is conditional on
   **NVLink alone**. The [ledger reach column](../TargetLedger.md#reading-platform-evidence-for-the-distributed-rows)
   records fixed `global` launches for K1, K2, K10, K17, K18, K19, K21,
   D4 A2A and D5. This setting alone gives no evidence that a launch needs
   third-PE visibility or that the participating devices satisfy the
   condition. The separate D1 two-call comparison and the global-only D3
   comparisons are unsigned. An inter-node deployment cannot rely on the
   NVLink-only exception, including for K17/K18 and D3. The multi-node
   geometry for K17 and K18 is mathematical only.

   The signed K6 host-return results allow `ownRank`. The D4 ring fixes
   `ownRank`. The two-reach D5 model is separate from the eleven signed
   D5 entries. If reading (b) is selected, applying any result that relies
   on the stronger visibility requires a new justification under the
   narrower rule. The choice between (a) and (b) remains open.

5. **Triton version in the `triton-dist` environment (bounded by
   [VersionTable.md](VersionTable.md); #1696).** Closed as a version-boundary
   entry in the canonical version table [VersionTable.md](VersionTable.md):
   semantics are read from NVSHMEM 3.6.5, the CUDA C++ memory model pages as
   accessed, and the docstrings at the pinned commits; other versions are
   outside the claim. Triton-distributed (`7908e4e`) bundles Triton at commit
   `f797708` (installed as patched `3.7.1` in the GPU `triton-dist`
   environment), whereas the base-atomic inventory of section 7 uses `v3.5.1`.
   Only `tl.atomic_add` (E-TR1) was confirmed identical at both commits (plus
   `cast`/`extern`/`static_assert` checked at `f797708` in
   [PointerCasts.md](PointerCasts.md)); other base-Triton docstrings and GPU
   `3.7.1` runtime behavior were not compared against `v3.5.1` and lie outside
   the claim.

6. **`dl.wait` on a word that an NVSHMEM signal writes (decided 2026-11-23).** The kernel of
   tutorial 07 waits with `dl.wait(..., "gpu", "acquire")` on words that
   `putmem_signal_block` writes (E-TD17). D5 reads the wait as loads of the
   CUDA C++ model; the signal write is an NVSHMEM signal operation, and E-NV12
   makes a concurrent access by anything else undefined. In the signed event
   interface the two are of different families and conflict (LIT-b07), and no assumption removes it. The user selected the repaired single-family proof target in section 9. The original remains a finding to report upstream near project end. (The former item 6, cross-GPU atomic support, was
   decided on 2026-11-13: A8.)

7. **K15 under A8, to revisit** (I10; decided on 2026-11-21). K15 is kept as
   proved under A8 and is not claimed on a platform that selects it. Revisit
   when a run records the attribute.

Closed by the decisions of 2026-11-21 and no longer listed: base Triton
strings (clause (d) of A1), `tl.load(volatile=True)` of base Triton, the
grid-barrier docstrings (A9), the CUDA Programming Guide sentence on
`__syncthreads` (D8), the order through the group and warp barriers (A5), the
spin forms outside A3 and the carrier of wait-and-swap (A3), what a fence
after a block barrier covers (D7 stays), and the rows at `71e7145` for a port
at `9ba8a605` (A10). Cross-GPU atomic support was closed on 2026-11-13 (A8).

### Closure of prior "Not checked" items

Every item from the prior "Not checked in this revision" list (ticket [#1700](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1700)) is closed below or assigned an explicit owner and ticket/boundary. Recorded GPU runs are empirical evidence only and do not establish memory-model semantics or replace formal proofs ([GpuExchangeProtocol.md](../GpuExchangeProtocol.md)).

| Prior "Not checked" item | Status | Evidence / disposition | Owner / ticket or boundary |
| --- | --- | --- | --- |
| Call graph from each kernel to the helpers it reaches (and reliance on `EventControlFlow.md` §2 for A3–A10) | Closed (vendored targets); explicit external boundary | `scripts/check_registry_affected_kernels.py` parses all 18 vendored pinned Python sources under `bench/dist/` with Python `ast`, builds the intra- and cross-module call graph, regenerates and gates the `AST call-graph trace` clauses in A1, A2, and A9, and classifies un-vendored `triton_dist.kernels.*`, TileScale, and DeepEP files as external boundaries. Confirmed: T06/T08 do not reach `reduce_scatter_ring_push_1d_intra_node_{kernel,rma_kernel}`; T07 does not launch any kernel in `allgather_gemm.py`; D4 `run_moe_reduce_rs` reaches `moe_utils.calc_gather_scatter_index_v2_kernel`'s direct `cooperative_barrier_on_this_grid` calls (outside A9's wrapper-only scope). | Closed in `#1700` (gated by `scripts/local_gate.sh`); external un-vendored helpers stay outside the vendored AST set unless vendored. |
| Signed assumption Statement hash pins (including A8 and A1–A16, A20, B3(b), N5′) | Closed | Every §7 signed assumption Statement (all 24 `A1`–`A24`, both `B3(b)` entries, and `N5′`, plus A14's two subclauses; `A24` drafted under `#1800` pending owner signature) is now pinned by SHA-256 in `scripts/check_registry_affected_kernels.py` and in its §7 metadata without modifying a single byte of any signed Statement text. | Closed in `#1700` (gated by `scripts/local_gate.sh`). |
| Runtime applicability of the later NVSHMEM 3.8.0 signal-wait visibility fix (E-NV25 vs 3.6.5 / 3.7.2) | Claim boundary (owner list 38, [#1694](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1694)) | Applicability to a project run: cannot tell. The 3.6.5 and 3.7.2 device wrappers lack the post-wait visibility call present in 3.8.0. Proofs rely on D9 (§10 item 3), with A22 explicit for D4, A23 explicit for the D3 R rows, and A24 explicit for T08 rows 180–181 (drafted under `#1800`). | Project owner / `#1694` (header comparison and contract boundary). |
| NVSHMEM versions and P2P capabilities on the GPU node | Partly open (NVSHMEM versions & topology closed; per-batch `env.json` P2P native-atomic logging open) | Recorded `fork/gpu-results` `env.json` bundles establish: `triton-dist` env (`dist-env-check-003`, `internode-logical-env-002`, `t08-path-001`) runs `nvshmem_library: 3.6.5`, `nvshmem_bindings: 0.3.0`, CUDA `12.6`, driver `565.57.01`; `tilescale` env (`env-check-tilescale-001`) records NVSHMEM under the legacy key `nvshmem: 3.3.20` (not `nvshmem_library`), and `tilescale-deepep` env (`env-check-tilescale-deepep-001`, `deepep-v1-*`) records `nvshmem_library: 3.3.20`. Host topology ([GpuInterNodeRuns.md](../GpuInterNodeRuns.md)): `6× NVIDIA H800 PCIe` (`sm_90`), NVLink pairs `0–1`, `2–3`, `4–5`, PCIe-only between pairs. Pairwise `cudaDevP2PAttrNativeAtomicSupported` was logged in `stdout.log` by `internode-logical-rs06-001` (`native atomics 1` on one NVLink pair) and `internode-logical-rs06-2x2-002` (`native atomics between visible devices: 0-1:1 0-2:0 0-3:0 1-2:0 1-3:0 2-3:1` across 4 GPUs; `0-1:1` per 2-GPU logical node), but `env.json` itself does not log the attribute across batches and pair `4–5` was not included in that printout. | Versions/topology closed in `#1700`; recording `cudaDevP2PAttrNativeAtomicSupported` in `env.json` / on every A8-citing batch owned by GPU operator and project owner (§10 item 7, `#1700` follow-up). |
| "Nothing was compiled or run" for A3–A10 and D8 | Partly open | **A3:** K11 ran on 2× H800 in `internode-logical-rs06-001` (`one_node/tutorial_context`, `one_node/harness_context`, `logical_nodes/harness_context` `ok`; `logical_nodes/tutorial_context` `timeout`; `dist-tutorials-002` ran the repaired T05 on 2× H800 and passed, #1863); K15/K16 fallback was not run (requires a platform where `cudaDevP2PAttrNativeAtomicSupported` is 0, whereas `internode-logical-rs06-001` logged `native atomics 1` and `internode-logical-rs06-2x2-002` used the global NVSHMEM barrier). **A4, A5, A6, A7, A10:** In `fork/gpu-results`, `deepep-v1-intranode-001` ended in `runtime_error` on both tests (`intranode/identity`, `intranode/rank_weighted`) during K22 `get_dispatch_layout_main` compilation; the completed 2× H800 batches that ended `ok` — `deepep-v1-intranode-002` (`identity`, `rank_weighted`), `deepep-v1-variant-intranode-001` (`identity`, `rank_weighted`), `deepep-v1-variant-intranode-002` (`identity`, `rank_weighted`), and `deepep-v1-variant-intranode-003` (`rank_weighted`, small-ring config) — each compiled and ran K22 (`get_dispatch_layout_main`), K23 (`notify_dispatch_main`), K25 (`dispatch_main`), K27 (`cached_notify_combine_main`), and K28 (`combine_main`). Neither cached-dispatch kernel K24 (`cached_notify_dispatch_main`) nor K26 (`cached_dispatch_main`) was run in the uncached harness; K25, K26, and K28 have offline `nvcc -arch=sm_90a` compilation records in [DispatchVariant.md](../../experiments/interp_gpu/deepep_v1/DispatchVariant.md) and [CombineVariant.md](../../experiments/interp_gpu/deepep_v1/CombineVariant.md). **A8:** A8-citing kernels ran in `tutorial01-original-smoke-001` (`tutorial01/original` `ok`), `dist-tutorials-001` (`tutorial01/original`, `tutorial01/fixed` `ok`, native peer atomics true on 0->1 and 1->0, #1862), `dist-tutorials-002` (`t05/*` `ok`, #1863), `internode-logical-rs06-001` (3 of 4 tests `ok`, logging `native atomics 1`), and the four completed `deepep-v1-*` batches (`deepep-v1-intranode-002`, `deepep-v1-variant-intranode-{001,002,003}`); P2P attribute logging status above. **A9:** K-M D2–D6 not compiled or run on `fork/gpu-results`. **D8:** `__syncthreads`-using kernels compiled and run in `tutorial01-original-smoke-001` (`ok`), `internode-logical-ag03-{001,2x2-001}` (`ok`), `internode-logical-rs06-001` (3 of 4 `ok`, `logical_nodes/tutorial_context` `timeout`), and `t08-path-001` (`one_node/tutorial`, `one_node/tutorial_heap_2e9`, `logical_nodes/tutorial`, and `logical_nodes/tutorial_heap_2e9` `ok`; `logical_nodes/forced_ring` and `logical_nodes/forced_ring_heap_2e9` `runtime_error`). | Empirical inventory recorded in `#1700`; unrun K15/K16 fallback owned by GPU operator / project owner (§10 item 7); unrun K24/K26 cached-dispatch path owned by project owner / `#179`; unrun K-M/A9 batches owned by GPU operator / `#1698`; `dist-tutorials-002` ran (#1863). |
| Files outside the two target sets were searched, not read, except cited lines | Boundary | Files outside the proof-target sets (`scripts/census/targets.tsv`, Decisions of 2026-11-12 item 10 and 2026-11-21 item 2) are intentionally out of proof scope and are not claimed by any theorem. | Project owner (explicit scope boundary; any future admission requires a dedicated scope ticket). |
| Whether the registry of ticket S5.3 holds the entries | Closed | All 27 §7 assumption entries (A1–A24, both B3(b) entries, N5′) plus the two `#897` counting-view readings and the second assumption of A14's reading 4 (`warp_quiet_completes_warp_calls`) (30 entries total) are registered in `VeriTile/Dist/Assumptions.lean` (`builtinTrustAssumptionDeclarations`), verified by `scripts/check_trust_kernel_labels.py` and `scripts/check_registry_affected_kernels.py`. | Closed in `#1700` (gated by `scripts/local_gate.sh`). |
| Whether a launch of a K-M kernel is a cooperative grid on a device (A9) | Open (explicit ticket) | No K-M GPU batch has run on `fork/gpu-results`; cooperative launch remains a launch-contract precondition (Decisions of 2026-11-23 item 5). | Project owner / GPU operator under `#1698` (MoE cooperative launch evidence). |
| CUDA Programming Guide page on cooperative groups (unused by A9) | Closed (non-dependency) | A9 rests on the pinned `common_ops.py` docstrings and the user's decision of 2026-11-21 and does not cite or depend on the CUDA Cooperative Groups guide page. | Closed in `#1700` (no further check unless project owner reopens A9). |
| D4 `moe_utils.calc_gather_scatter_index_v2_kernel` direct `cooperative_barrier_on_this_grid` calls (AST call-graph finding) | Boundary | AST call-graph trace found that D4 host `run_moe_reduce_rs` → `calc_gather_scatter_index_v2_triton` launches `calc_gather_scatter_index_v2_kernel` (`bench/dist/moe/moe_reduce_rs/moe_utils.py:261,294`; pin lines 258, 291), which calls `cooperative_barrier_on_this_grid` directly, outside A9's wrapper-only signed Statement (A9 Statement unchanged). D4's signed claims (`a2a_*` and `ring_*` over `Kernels.a2aConsumerBody`, `A2AConsumerSound`, and `RingConsumerSound` behind a model GEMM-store segment) do not prove or depend on this input-routing/index-calculation helper kernel (stubbed in `check_host_rounds.py` and unreferenced by any D4 Lean proof). | Project owner / `#1590` (D4 unsigned scope) and `#1698` (MoE cooperative launch evidence); any future routing-kernel proof scope requires an explicit owner decision rather than widening A9. |


## Signal-word counting views

S4 reads a word counter from the single physical cell at its address, using the natural tag. A frontend launch imports the source allocation with `SignalRegion.Reading.install` and supplies its address layout to `SignalRegion.CheckedRun`. The same cell carries the value returned to a waiting program. The registry records the following source readings.

| Reading | Source evidence | Admission at the source boundary |
| --- | --- | --- |
| `nvshmem_signal_uint64` | NVSHMEM 3.6.5 NV-SIG / NV-SYNC in §4.2 and E-NV10–12. The CUDA binding casts the pointer and comparison operand to uint64. The pinned utility selects torch.int64 because the binding lacks uint64. [CUDA binding](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/extra/cuda/libnvshmem_device.py#L572-L590), [allocation](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L570-L572). | An int64 backing word supplies its unsigned bit pattern, including bit 63. The unsigned and signed input variants check their respective source tags and mathematical bounds. The pointer client returns the observed word and publishes SET or modulo-64-bit ADD at the peer. A frozen S4 adding bump can represent only a sum below 2^64. |
| `typed_flag_bounded_count` | T01 allocates its signal using the pinned dtype and compares or publishes it using dl.wait/notify. K11 uses CAS 0→1 and 1→0 on the tutorial's int32 allocation before K10 consumes the scattered payload. [T01](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/01-distributed-notify-wait.py#L83-L162), [T05 allocation](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py#L256-L264), [CAS loops](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L168), [typed load/store](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/language/extra/cuda/language_extra.py#L583-L715). | A signed width-w flag can represent each checked source comparison and write in the range 0 ≤ n < 2^(w−1). Its source-facing loads return the signed value. The physical counter always contains a natural. The K10/K11 model-private stream handoff words additionally use A12. |

A typed wait, notify or CAS requires a declared physical signal address. NVSHMEM pointer-view clients declare their signal allocations at launch. When the source quotation supplies an element declaration, including through `with_triton_signature`, lowering compares it to the reading at the resolved address. For a source without element declarations the caller supplies the storage ABI.

A checked schedule uses the real S4 transition with the same states, events and returned values. It checks individual events inside a group at their own pre-state, and checks delayed transfer completion against the actual pending transfer. Source flag accesses through supported typed load/store and CAS forms have explicit events. A base segment whose write footprint includes a declared flag is outside this execution fragment. An abstract call-table result alone does not establish that an execution meets these checks.

### Existing wait-crossing proofs and their witnesses

The prior witnesses were checked against main at b0e032536. The new composed client, `TritonDistShmem.Counting.signedAllocationFires`, starts at a signed int32 allocation containing 8 and executes the generated segment and actual GE 7 wait, returning 8 in the frozen scheduler. A concrete counting
model witnesses its own theorem. Correspondence with a signed source allocation
also needs the applicable reading and its checks.

| Claim family | Witness or remaining gap |
| --- | --- |
| T01 original, EQ and GE, signal/phase monotonicity and the race prefix | `tests/lean/dist/Tutorial01.lean`, `prefixRuns` is an actual producer and consumer run with successful word waits and a phase wait. The file proves the prefix parametrically. It contains no closed `prefixRuns` instance at `putCellWrites`, `zeroState` and `zeroState_signal`. Its `witness_concrete` proves monotonicity for both EQ and GE. The scope-only `ScopeCheckTutorial01.appendix_scope_consistent` checks a handoff description; source-level progress of the fixed appendix is **possibly vacuous** from that checker alone. |
| T01 fixed system-scope model (K1) | `Tutorial01Sys.t01_detRaceFree` transfers to the same launch through `E2ReadsFromDetermined.t01_detRaceFree_transcription`. With natural-zero signals, `E2ReadsFromDetermined.t01_witness` completes the three-round schedule, fires its word waits and identifies the producer store read on queue slot 0. This is the fixed script's S4 witness. |
| K11 and barrier reads-from families | In `tests/lean/dist/E2ReadsFromDetermined.lean`, `k11_witness` completes the two-rank CAS script with zero-initialized flags and identifies the writer of flag (0, 1). `barrier_witness` supplies a complete schedule and payload read for each barrier variant (word or phase), given the zero initial counter. Only the word variant witnesses a word wait. These witnesses use natural-tagged abstract memory. |
| T05 stream wait, K10 reduction and K11 CAS flags in `race_free`, `model_t05` and `t05` | `tests/lean/dist/Tutorial05.lean:witnessed` supplies a complete, race-free two-rank run with exact output cells. `Tutorial05Completes.waitTurn` and `casTurn` distinguish S4 waits from CAS branches; `paddedCompleteRun` also exercises padding. `Tutorial05CAS.k11_completes` covers a standalone full CAS round. K11 CAS success is distinct from a word-count wait firing. |
| Counting launch, `CountingRuns.counterDetRaceFree` | `CountingWitness.completeCounterWitness`, including the successful reader `Fire.wait` on the two producers' GE 2 word. |
| Regression `WordCounterCheck.word_launch_not_detRaceFree` | `WordCounterCheck.prefixRun` uses `waitHalf` between the two increments and proves the expected history. |
| DeepEP channel's stale head and reuse race | `DeepEPChannel.wrapRun` reaches the successful GE 1 word wait and finishes the seven-event history used by `dispatch_channel_not_drf`. `pollFirst` is the separate premature-poll counterexample; its initial poll does not witness successful reuse. |
| Single-slot, two physical cells and capacity-two queue refinements | `IndexQueueSingleSlotWitness.completeScheduled`, `IndexQueueTwoCellRefines.concreteAllSchedules`, and `IndexQueueCapacityTwoClient.completedReuse` instantiate the respective models. The two-cell run records the successful publication wait; capacity-two also exercises reuse. |
| Generic conditional or prefix results on arbitrary launches (including `IndexQueueRoomWait.roomWaitValue`, wait monotonicity and HB/scope soundness) | Without a particular launch, initial memory, reachable cursor and satisfied comparison, successful observation remains **possibly vacuous**. Queue witnesses above instantiate only their stated launches. A bare prefix invariant or a `CountMonotone` proof supplies no firing instance. |
| T02, T06, T07/T08 and MoE source correspondence | Source/ABI checks, T06 arithmetic order, and T08's tile-index lemma do not produce a completed word-wait launch. Source-level safety across a wait on those sources remains **possibly vacuous** wherever only such evidence is cited. |

`StorePublication.witness_concrete` executes its writer to publish 1. Its universal threshold argument constrains a receiver if it waits. A firing receiver in that particular launch remains **possibly vacuous** from the committed witness. The generic stream-order, HB and queue lemmas likewise need the concrete executions in the table for any source-level use.
