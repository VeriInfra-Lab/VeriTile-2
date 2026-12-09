# TileLang source syntax

Import `VeriTile.TileLang` to quote a factory or a direct JIT kernel. Both `tilelang { … }` and `tilescale { … }` return a `VeriTile.TileLang.Program`. The grammar is shared. The selected mode is stored on the typed object. This revision implements the user's T1–T10 decisions for A3.1. The signature is described in [Typed objects and admission](#typed-objects-and-admission). [Decisions](https://github.com/VeriInfra-Lab/VeriTile-2/issues/83#issuecomment-7197427447) · [Additional acceptance criteria](https://github.com/VeriInfra-Lab/VeriTile-2/issues/83#issuecomment-7197942972)

## Quoting a kernel

```lean
import VeriTile.TileLang
open VeriTile.TileLang

def copy_when : Program := tilelang {
  def factory(n, enabled): {
    if enabled: {width = n} else: {width = 1};
    @T.macro def move(src, dst): {T.copy(src, dst)};
    @T.prim_func def run(X: T.Tensor([width], T.float32), Y: T.Tensor([width], T.float32)): {
      with T.Kernel(width) as b: {move(X, Y)}
    };
    return run
  }
}
#guard copy_when.accepted
```

A factory contains static assignments, assertions or branches, earlier-declared local `@T.macro` procedures, one `@T.prim_func` with distinct tensor parameters, and a return naming that exact function. Its primitive function may have a static prelude followed by exactly one top-level launch. A second launch, a launch nested in a host loop, or a launch inside a macro fails admission, including when that macro is called from the kernel. A macro can return a value explicitly. A statement-only macro cannot supply an expression. Calls use the declared arity and a macro cannot shadow another declaration or `range`. Parallel and grid binders must be distinct and their count must match the dimensions.

A direct `@tilelang.jit` form has a fixed sequence. Static name/tuple assignments, tensor declarations, assertions and static branches precede exactly one top-level `with T.Kernel`; the function ends with one return. The return names every tensor that a top-level prelude statement `name = T.empty(…)` creates, each once, as one name or a tuple, and no other prelude statement binds that name. Returning a parameter, a list, a duplicate or only some of the `T.empty` tensors fails admission (#959). The pinned frontend accepts only `T.empty` tensors, as many as were created ([`tilelang/language/eager/builder.py` L882–889](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/eager/builder.py#L882-L889)). It lets a duplicate through, which is rejected later on the TVM-FFI compile path ([`tilelang/jit/abi.py` L28–29](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/jit/abi.py#L28-L29)), while the C backend would compile it. Rejecting duplicates is a deliberate narrowing. `T.empty` is admitted only as the whole value of a top-level prelude statement `name = T.empty(…)`, and an output name is bound nowhere else: not in a static branch, not in the kernel body, and not by a kernel or loop binder; an element write `name[i] = …` is not a binding (#1022). In the pinned frontend a bound `T.empty` value becomes a new function argument ([`builder.py` L745–756](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/eager/builder.py#L745-L756)), and that fails once a kernel, loop or `if` frame is open ([`src/tirx/script/builder/utils.h` L67–72](https://github.com/TileLang/tvm/blob/0215a96cba91eabac903afa4ec1e42c99257e4c3/src/tirx/script/builder/utils.h#L67-L72) at TVM `0215a96c`). Under a static condition the frontend runs only the taken branch, so a `T.empty` there is an output that is not returned, and a rebinding there makes the return name something other than a `T.empty` tensor. A `T.empty` nested in another call, an unpacked tuple, a conditional expression or a parameter default fails too. Admission also rejects forms the frontend accepts, as deliberate narrowings: a `T.empty` or a rebinding in a branch that is not taken, a `T.empty` in a tuple, list or assertion that is never bound (the tuple is returned unbound, [`builder.py` L686–689](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/eager/builder.py#L686-L689)), and the alias `W = Z; return W`. Device operations in the host prelude, a kernel inside a host loop, a second launch, a nested launch and a return from inside the device body fail admission. An in-kernel `if is_causal:` retains the same typed branch form as an index-dependent condition. #90 owns specialization and the decision whether it can remove a branch.

Before the outer function a source can declare a one-parameter top-level layout helper. Its entire body must be `return T.Layout(buffer.shape, lambda coordinates: expression)`. The input and coordinates are bound names. The coordinate expression contains only those coordinates, natural literals, lists or tuples, and `+`, `-`, `*`, `//` or `%`. A memory read, arbitrary function call, captured name or extra statement fails the helper grammar. Roots 3 and 4 use precisely the original declaration and call.

## Typed objects and admission

The A3.1 signature covers `Program`, `Definition`, `Procedure`, `Statement`, `Place`, `Parameter`, `Value`, `Index`, `Argument`, `LayoutHelper`, `JitOption`, `OptionKey`, and their mode and operator tags `Mode` and `Binary`, together with the two exclusion theorems `syntacticCall_tileLang_excluded` and `syntacticCall_tileLang_closed` on the classifier that the parser applies to call and value names in TileLang mode. What is signed is the shape of these types and the exclusion list. `syntacticCall_tileLang_excluded` enumerates the 27 pinned exports that the TileLang classifier rejects, and `syntacticCall_tileLang_closed` says that it rejects every other qualified name outside the pinned surface. That a quotation naming one of them is a parse failure is established by tests, not by the signed theorems. The parser tests in `tests/lean/TileLangSyntax.lean` take the names from `explicitInstruction`, the same rule the theorem's list enumerates. They run each of the 27 names through the real parser: in `tilelang { }` they expect failure, and in `tilescale { }` they expect success. `Program.accepted` and `Program.lower` remain unsigned. [D1 and D2 decisions](https://github.com/VeriInfra-Lab/VeriTile-2/issues/83#issuecomment-7200986061) The source retains symbolic dimensions and dtype expressions. Equality and pattern matching distinguish a tensor annotation from an assignment, a slice from an index, and a statement call from a value. The parser's internal child offsets are not the admission contract. [AST](../VeriTile/TileLang/DSL/Ast.lean) · [Admission](../VeriTile/TileLang/DSL/Accepted.lean) · [Typed readback and negative clients](../tests/lean/TileLangSyntax.lean)

`Program.accepted : Program → Bool` is a total decision procedure over the complete typed object, including hand-constructed objects. It checks mode, options, the outer-function shape, local binding and arity, permitted calls and exact keyword combinations, nested operands, and binders. This is a decision about membership in the admitted source fragment. Symbolic values may still need a dtype, shape, scope or ordering contract before the kernel can execute. Every extension of admission must be reported by the coordinator as a tier-A decision naming the new forms it admits.

Braces delimit suites, semicolons separate statements and double quotes delimit strings. A proof quotation must be produced by the committed transcriber and pass its `--check`; hand-written samples serve as regression tests. The quotation rejects Lean line and block comments. In particular a Python subtraction such as `a --b` cannot silently lose its second operand. The generated precedence suite compares typed operator trees to CPython for 259 expressions and rejects all 36 two-comparison chains. It also checks 56 TileScale expressions involving logical operators, comparisons and conditionals, including logical operands in all three conditional positions. [Precedence generator](../scripts/generate_tilelang_precedence.py) · [Public client](../tests/lean/TileLangPrecedence.lean)

`out_idx` and the spelling and Boolean value of the permitted pass configurations are literal source options. `out_idx` is admitted only on a factory: the pinned frontend rejects it in eager (direct) mode ([`tilelang/jit/__init__.py` L418](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/jit/__init__.py#L418)), where the `T.empty` return declares the outputs (#1022). `Program.fastMath` returns `some true`, `some false` or `none`. Every floating-point theorem for a TileLang program must state the selected `TL_ENABLE_FAST_MATH` setting as an explicit premise (including explicit absence where applicable). Roots 1–4 set it to true. This syntax decision supplies no IEEE or fast-math semantics.

## Value names

The grammar preserves local names, dotted attributes such as `X.ndim`, and pinned language exports used as values, including members such as `T.GemmWarpPolicy.Square`. The TileLang opcode exclusions still apply. `Program.accepted` admits ordinary source identifiers, `X.shape` and `X.dtype`, the six dtype values `T.float16`, `T.float32`, `T.bfloat16`, `T.int32`, `T.int64`, `T.bool`, and `T.GemmWarpPolicy.FullRow`. Other parsed value names, including bare `T.exp2`, fail admission. Its call with one expression operand has a separate admitted signature.

Decimal AST nodes retain their spelling. Admission recognizes an unsigned integer part, followed by a fraction with at least one digit, an exponent, or both. The exponent may have a sign and requires at least one digit. Leading zeroes before another integer digit and surrounding whitespace fail admission. A minus on the entire literal is a separate unary node. This check reduces in the Lean kernel.

## Name × arguments × status

The generated call matrix inventories all 717 distinct exports of the pinned CUDA `tilelang.language.__all__`, including names re-exported by the pinned TVM gitlink. A live Lean client exercises the typed admission decision for every export in expression, statement, iterator and prelude positions, and checks specialized forms for launches, annotations and transfers. The matrix records 59 partially admitted names, 631 with no admitted call and 27 explicitly excluded names. Two coordinator decisions added admissions after A3.1: `T.dynamic` (#84) and the thread-local allocations `T.alloc_local` and `T.alloc_var` (#85, see [Kernel context and allocations](#kernel-context-and-allocations)). #1323 added the reducer allocation `T.alloc_reducer` (same section). A3.5 (#87) added the loop forms `T.Serial`, `T.serial`, `T.Vectorized`, `T.vectorized` and `T.Persistent` (see [Loop forms](#loop-forms)). A3.6 (#88) added `T.reduce_min`, `T.reduce_absmax`, `T.reduce_abssum`, `T.cumsum`, `T.atomic_max`, `T.atomic_min` and `T.finalize_reducer` (see [Tile operators](#tile-operators)). A3.7 (#89) added `T.sync_threads`, `T.named_barrier_arrive` and `T.mbarrier_expect_tx` (see [Synchronization syntax](#synchronization-syntax)). `T.dynamic` takes one positional operand, optionally with a `dtype` keyword, and is admitted only in admission's prelude context. That context covers the outer, factory and `prim_func` static preludes, parameter defaults, tensor-annotation operands (including `prim_func` tensor parameters), static assert and branch conditions, and operands nested in other prelude calls. As with `T.const`, the operand can be any admitted value, so `T.dynamic(5, dtype=7)` is admitted. It is rejected everywhere else, including kernel, statement and iterator positions and a direct function's return value ([coordinator decision Q1 (a), tier A](https://github.com/VeriInfra-Lab/VeriTile-2/issues/84#issuecomment-7284845896)). A second client exercises typed objects constructed directly. Run `python3 scripts/generate_tilelang_surface.py --check --check-accepted` to compare the live results with the pinned matrix. `exportedNames` in `VeriTile/TileLang/DSL/Exports.lean` is generated from the same facts and is a recorded definition under the signed exclusion theorems. When the TileLang pin is bumped, the coordinator does not accept a change of `exportedNames` with `--accept-definitions`. The change goes to the user for re-signing, with the added and removed exports and the result of rerunning the instruction scan described under [Explicit exclusions](#explicit-exclusions). [Live classifier](../tests/lean/TileLangAcceptanceSurface.lean) · [Hand-constructed clients](../tests/lean/TileLangManualAcceptance.lean)

Each row identifies the basis and admitted shape. The table below gives shorthand for the observed pairs in the nine-root census. Numbers count positional operands; keywords are required in each stated alternative, may change order, and cannot repeat. A cited root witnesses the occurrence even when its outer form independently fails admission. [Complete call matrix](generated/TileLangCallMatrix.md) · [Census](census/MinimalSyntax.md#tilelang) · [Complete public roots](../tests/lean/TileLangPinnedRoots.lean)

| Call | Positional operands and keywords | Roots | Admission of this form | Test root |
| --- | --- | ---: | --- | --- |
| `T.Kernel` | 1–3 grid coordinates, optionally + `threads`; the binder count equals grid rank | 9 | accepted | 1 |
| `T.Tensor` | 2, in tensor annotations | 9 | accepted | 1 |
| `T.ceildiv` | 2 | 9 | accepted | 1 |
| `T.copy` | 2 | 9 | accepted | 1 |
| `T.alloc_fragment` | 2 or 1 + `dtype` | 8 | accepted | 1 |
| `T.alloc_shared` | 2 or 1 + `dtype` | 7 | accepted | 1 |
| `T.gemm` | 3, then any of `transpose_A`, `transpose_B`, `policy`, `clear_accum`, positional or keyword | 7 | accepted | 1 |
| `T.Parallel` | 1 or 2 | 6 | accepted | 1 |
| `T.Pipelined` | 1 or 2, optionally + `num_stages` | 6 | accepted | 1 |
| `T.clear` | 1 | 6 | accepted | 2 |
| `T.exp2` | 1 | 5 | accepted | 1 |
| `T.const` | 1 | 4 | accepted | 6 |
| `T.if_then_else` | 3 | 3 | accepted | 1 |
| `T.max` | 2 | 3 | accepted | 1 |
| `T.reduce_sum` | 2, then `dim` and `clear`, positional or keyword | 3 | accepted | 1 |
| `(local function: undecorated)` | 1; `make_dq_layout(dQ)` | 2 | accepted with the original top-level declaration | 3–4 |
| `range` | 1, 2 or 3 | 2 | accepted | 2 |
| `T.Layout` | 2; the second operand is a coordinate lambda | 2 | accepted | 3 |
| `T.annotate_layout` | 1 | 2 | accepted | 3 |
| `T.empty` | 2 | 2 | accepted | 8 |
| `T.fill` | 2 | 2 | accepted | 1 |
| `T.infinity` | 1 | 2 | accepted | 1 |
| `T.min` | 2 | 2 | accepted | 5 |
| `T.reduce_max` | 2, then `dim` and `clear`, positional or keyword | 2 | accepted | 1 |
| `T.use_swizzle` | 1, then `order` and `enable`, positional or keyword | 2 | accepted | 6 |
| `math.ceil` | 1 | 1 | accepted | 7 |
| `T.alloc_barrier` | 1 | 1 | accepted | 9 |
| `T.atomic_add` | 2 | 1 | accepted | 4 |
| `T.floordiv` | 2 | 1 | accepted | 4 |
| `T.log2` | 1 | 1 | accepted | 1 |
| `T.mbarrier_arrive` | 0 + `mbarrier` | 1 | accepted | 9 |
| `T.mbarrier_wait_parity` | 0 + `mbarrier, parity` | 1 | accepted | 9 |
| `T.tma_copy` | 2 + `barrier` | 1 | accepted | 9 |
| `T.ws` | 1 | 1 | accepted | 9 |

| Statement | Accepted target forms | Roots | Syntax rule |
| --- | --- | ---: | --- |
| `Expr` | A listed effectful call or a declared local macro as a statement | 9 | `operation` |
| `With` | `T.Kernel` with one name or a coordinate tuple; `T.ws(role)` | 9 | `kernel`, `grid`, `role` |
| `Assign` | Name, name tuple, or subscript followed by `=` and an expression | 8 | `binding` |
| `For` | One binder per `T.Parallel` dimension or `T.Persistent` domain entry, one binder for the other [loop forms](#loop-forms) | 8 | `loop` |
| `AnnAssign` | Named `T.Tensor` annotation | 4 | `tensorStmt` |
| `If` | Runtime or captured condition in the kernel, static branch in the factory, optional else suite | 4 | `branch`, `staticBranch` |
| `Return` | Expression in a kernel or helper; the declared prim_func in a factory | 4 | `returnStmt`, `factory` |
| `AugAssign` | Name or subscript with `+=`, `-=`, `*=` or `/=` | 3 | `addAssignStmt`, `subAssignStmt`, `mulAssignStmt`, `divAssignStmt` |

### Explicit exclusions

**Criterion.** The rule has two parts.

- **Names with one of the six opcode prefixes are excluded because the name states the instruction family.** Their device code is not examined. This includes composite operators such as `wgmma_gemm`.
- **The "directly the instruction" criterion applies only to names outside the six prefixes.** Such an export counts as an explicit call only if its device code **is directly** a WGMMA, TCGen05 or proxy-fence instruction. An operation that merely contains such an instruction among other work is kept.

The user may change how composite operators with a prefix are treated (question Q-A on #680). `explicitInstruction` in `VeriTile/TileLang/DSL/Accepted.lean` implements the rule. It excludes six opcode prefixes (`wgmma`, `tcgen05`, `ptx_wgmma`, `ptx_tcgen05`, `fence_proxy`, `ptx_fence_proxy`, each as a whole name or followed by `_`) and six named exports. `syntacticCall_tileLang_excluded` lists the 27 pinned exports the rule rejects. The rule applies to calls, to values and to every component of a `T.` attribute chain, for example `T.WGMMATensorCoreIntrinEmitter.wgmma`.

| Explicit exclusions | Admission of this form |
| --- | --- |
| Explicit `T.wgmma(...)` and its variants (prefixes `wgmma`, `ptx_wgmma`) | parse failure |
| Explicit `T.tcgen05(...)` and its variants (prefixes `tcgen05`, `ptx_tcgen05`) | parse failure |
| Proxy-fence calls such as `T.fence_proxy_async()` (prefixes `fence_proxy`, `ptx_fence_proxy`) | parse failure |
| WGMMA synchronization calls `T.warpgroup_arrive()`, `T.warpgroup_commit_batch()`, `T.warpgroup_wait(n)`, `T.wait_wgmma(id)` | parse failure |
| TMEM allocation `T.alloc_tmem(...)` and deallocation `T.deallocate_tmem(...)` | parse failure |

The six named exports and the instructions their device code issues:

| Export | Python binding | Device function | Instruction |
| --- | --- | --- | --- |
| `T.warpgroup_arrive` | [`builtin.py` L540](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/builtin.py#L540) | [`intrin.h` L70–72](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/intrin.h#L70-L72), `cute::warpgroup_arrive()` | `wgmma.fence.sync.aligned` |
| `T.warpgroup_commit_batch` | [`builtin.py` L549](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/builtin.py#L549) | [`intrin.h` L79–81](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/intrin.h#L79-L81), `cute::warpgroup_commit_batch()` | `wgmma.commit_group.sync.aligned` |
| `T.warpgroup_wait` | [`builtin.py` L558](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/builtin.py#L558) | [`intrin.h` L88–90](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/intrin.h#L88-L90), `cute::warpgroup_wait<N>()` | `wgmma.wait_group.sync.aligned N` |
| `T.wait_wgmma` | [`builtin.py` L872–882](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/builtin.py#L872-L882) | [`intrin.h` L97–99](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/intrin.h#L97-L99), `cute::warpgroup_wait<N>()` | `wgmma.wait_group.sync.aligned N` |
| `T.alloc_tmem` | [`allocate.py` L253](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/allocate.py#L253); [`lower_shared_tmem.cc` L489](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/cuda/transform/lower_shared_tmem.cc#L489) inserts `ptx_init_tensor_memory` | [`tcgen_05.h` L15–35](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/tcgen_05.h#L15-L35), `tl::tmem_allocate` | `tcgen05.alloc` |
| `T.deallocate_tmem` | [`builtin.py` L277](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/builtin.py#L277); [`lower_shared_tmem.cc` L94](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/cuda/transform/lower_shared_tmem.cc#L94) lowers it to `ptx_deallocate_tensor_memory` | [`tcgen_05.h` L37–58](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/tcgen_05.h#L37-L58), `tl::tmem_deallocate` | `tcgen05.dealloc` |

For the WGMMA rows, the instruction is the inline assembly of CUTLASS `include/cute/arch/mma_sm90_gmma.hpp` at the TileLang gitlink `b2dd65dc`: L53 `wgmma.fence`, L67 `wgmma.wait_group` and L80 `wgmma.commit_group`. The two TMEM rows go through a lowering pass; the user decided on 2026-11-27 (P2) that the rule covers them. The prefix rule also excludes the instruction-selecting tile operators `wgmma_gemm`, `wgmma_gemm_sp`, `wgmma_mma`, `tcgen05_gemm`, `tcgen05_gemm_blockscaled`, `tcgen05_gemm_sp`, `tcgen05_mma` and `tcgen05_mma_blockscaled`. They are composite, so the "directly" criterion would keep them. They are excluded only because each name states its instruction family explicitly.

**Scan method.** `scripts/scan_tilelang_instructions.py` follows every export in `scripts/fixtures/tilelang_surface/exports.tsv` from its pinned definition to device code. It reads the pinned Git objects of TileLang and TVM and never executes them.

1. *Export to intrinsics.* It parses the export's definition at the recorded path and line as a Python AST. It collects every string constant that names an intrinsic (`tl.<op>`, `tir.<op>`) or a device function (`tl::<fn>`). Calls to Python helpers are not followed. The two TMEM exports get their intrinsic from the LowerSharedTmem pass, which is cited above.
2. *Intrinsic to device functions.* In `src/cuda/codegen/codegen_cuda.cc`, it takes the branch `op->op.same_as(tl::<op>())` or `same_as(builtin::<op>())` up to the next branch. It collects every string literal there that starts with `tl::<fn>`.
3. *Device function to instructions.* It finds every `TL_DEVICE` function, `struct` or `class` named `<fn>` under `src/tl_templates/cuda/`. In its body it looks for inline-assembly strings that begin with `wgmma.`, `tcgen05.` or `fence.proxy.`, and for calls to the CUTLASS SM90 WGMMA functions `cute::warpgroup_arrive`, `cute::warpgroup_commit_batch`, `cute::warpgroup_wait` and `cute::SM90::GMMA::…`. It also searches the bodies of functions and structs of the same file that this body names, transitively.

Every export whose forward chain reaches an instruction family, and every excluded export, is a row of `scripts/fixtures/tilelang_surface/instructions.tsv`. An export that reaches an instruction but is not excluded must be listed with a reason in the script, otherwise the scan fails. `python3 scripts/scan_tilelang_instructions.py --check` confirms three things are the same list: the excluded rows, the list of `syntacticCall_tileLang_excluded` and the matrix's `never` rows. With `--sources TILELANG_GIT TVM_GIT --check` it first rescans the pinned sources and compares the result with the fixture.

**Forward result at the pin.** 160 exports have an intrinsic chain. Of the exports outside the prefix rule, six reach an instruction and are excluded by name (the table above): four directly, and the TMEM pair through LowerSharedTmem. Four CLC exports reach a proxy fence inside composite device code and are kept. The reverse scan below traces two more composite exports through the copy lowering pass.

**Checked and kept.**

| Export or group | Reason it is kept |
| --- | --- |
| `clc_get_first_ctaid_x`, `clc_get_first_ctaid_y`, `clc_get_first_ctaid_z`, `clc_is_canceled` | Composite. The device function decodes a cluster-launch-control response from shared memory and then calls `clc_fence_proxy_async_shared_cta` ([`cluster.h` L161–203](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/cluster.h#L161-L203)). The proxy fence is one step of the decode, not the call itself. |
| `warpgroup_fence_operand` | Issues no instruction. Its device function is an empty `asm volatile("")` register barrier ([`intrin.h` L105–117](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/intrin.h#L105-L117)). |
| `copy_cluster` | Composite cluster copy. The destination-block annotation selects the intrinsic `tl.tma_store_cluster`. Its device function maps the remote addresses, fences the proxy and issues a bulk copy. [Lowering](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/cuda/op/copy.cc#L295-L310) · [Device function](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/copy_sm90.h#L56-L88) |
| `copy` | Composite TMEM copy. Buffer direction and element packing select a load or store specialization. The device wrapper waits for completion. [Lowering](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/cuda/op/copy.cc#L1545-L1607) · [Device wrappers](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/copy_sm100.h#L190-L352) |
| `gemm`, `tma_copy` | Composite tile operators lowered by passes. The forward scan finds no direct chain. |
| `tma_load`, `tma_store_arrive`, `tma_store_wait` | TMA device functions. Their chain reaches no WGMMA, TCGen05 or proxy-fence instruction. |
| `alloc_wgmma_desc`, `alloc_tcgen05_instr_desc`, `alloc_tcgen05_instruction_desc`, `alloc_tcgen05_smem_desc` | Allocate a descriptor buffer through `alloc_descriptor` ([`allocate.py` L380–395](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/allocate.py#L380-L395)) and issue no instruction. |
| `initialize_wgmma_descriptor`, `initialize_tcgen05_descriptor` | Their device functions write descriptor bitfields ([`common.h` L1173–1191](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/tl_templates/cuda/common.h#L1173-L1191)) and issue no instruction. |
| `compute_gmma_descriptor`, `compute_umma_descriptor` | Host-side descriptor arithmetic in the macro generators. |
| `WGMMATensorCoreIntrinEmitter`, `TCGEN05TensorCoreIntrinEmitter` and the other emitter classes | Host-side Python classes that generate kernels. As a value, the class name is not a call. Its excluded methods are rejected when they are named through `T.` (see the known limitations below). |

**Reverse scan.** Starting at every file in the pinned CUDA template tree, the same command finds instruction sites inside device functions. It distinguishes overloads and template specializations and matches inline PTX or a CUTLASS call. All 55 emitting definitions in 10 of the 31 files have a recorded route. The inventory records at least one public route per emitting definition. Its 24 recorded endpoints comprise 18 of the 27 excluded exports, four CLC queries and the two composite copies above. Additional public paths can reach the same instruction, including through `T.gemm` macro lowering. [Function, instructions and route for each definition](../scripts/fixtures/tilelang_surface/instruction_emitters.tsv) · [Pinned source evidence for each route](../scripts/fixtures/tilelang_surface/instruction_routes.tsv)

| Emitting device functions | Definitions | Exported endpoint |
| --- | ---: | --- |
| SM90 dense and sparse register/shared WGMMA `Run` specializations | 4 | `ptx_wgmma_rs`, `ptx_wgmma_ss`, `ptx_wgmma_sp_rs`, `ptx_wgmma_sp_ss` |
| Warpgroup arrive, commit, wait and wait-WGMMA | 4 | `warpgroup_arrive`, `warpgroup_commit_batch`, `warpgroup_wait`, `wait_wgmma` |
| TCGen05 MMA shared/shared, tensor/shared and blockscaled specializations | 20 | `ptx_tcgen05_mma_ss`, `ptx_tcgen05_mma_ts`, `ptx_tcgen05_mma_blockscaled_ss` |
| TMEM allocation and deallocation | 2 | `alloc_tmem`, `deallocate_tmem` |
| TCGen05 thread-sync fences, vector copy and MMA arrival | 4 | `tcgen05_before_thread_sync`, `tcgen05_after_thread_sync`, `tcgen05_cp_warpx4`, `tcgen05_mma_arrive` |
| Proxy fence, CLC response fence, cluster store | 3 | `fence_proxy_async`, the four CLC queries and `copy_cluster` in the kept table |
| TMEM load/store specializations and their two wait helpers | 18 | `copy` |

**Limits of the scan.** The forward walk follows literal intrinsics and the explicit LowerSharedTmem cases. Python helper calls and other lowering passes can hide a route from that walk. The reverse inventory covers direct emissions in the pinned CUDA template tree. Its fixture names the intermediate source locations for routes through helpers and lowering passes. The reverse scan rejects assembly templates containing macros, unqualified warpgroup and SM90 FMA calls, and CUTLASS fence helpers until their emission behavior is reviewed. The ordinary gate runs the offline `--check` against the committed inventories. A dropped specialization row, a changed instruction set or a moved source witness can pass that offline check. At every TileLang pin bump, run `python3 scripts/scan_tilelang_instructions.py --sources TILELANG TVM --check` to compare both inventories and the recorded witnesses with the new pinned sources as part of decision p’s condition 3 re-sign procedure.

**Known limitations.** These forms parse in TileLang mode, and only the unsigned `Program.accepted` rejects them (coordinator decision R1 and user decision P2 (a), 2026-11-27). They are not rejected by substring, because a substring rule would also reject descriptor exports such as `alloc_wgmma_desc`, which issue no instruction.

- `T.call_intrin` and `T.call_extern` with an instruction string, for example `T.call_intrin("handle", "tl.fence_proxy_async")`.
- Bare callee names, for example a factory parameter `Y(X, X, X)`, or `wgmma_gemm(…)` without `T.`.
- An emitter class aliased through a local variable: `c = T.WGMMATensorCoreIntrinEmitter; g = c.wgmma`.
- An emitter method with no `_` after the opcode, for example `T.TCGEN05TensorCoreIntrinEmitter.tcgen05mma`.

An exported call outside these admitted forms can still be represented as a typed call for inspection. TileLang mode rejects the excluded names even when they are nested inside another expression or macro. An unrelated qualified call outside the pinned surface fails the grammar. Unbound local helpers fail admission. In particular, `T.call_extern` has no admitted external symbol. A future external-call whitelist would require a coordinator tier-A decision naming specific admitted symbols and contracts.

TileScale mode shares the grammar and recognizes separate control-flow and operand forms, including `while`, `break`, `continue`, Boolean `and/or/not`, and the registered `scope`, `dst_pe` and `leader_thread_extent` combinations. The TileLang-only negative tests do not impose a TileScale execution contract. #84–#90 own the layout, memory, operator and synchronization contracts recorded in their tickets.

## Outer parameters and the kernel signature

`Program.bind p args` gives the outer parameters Lean values. They are the parameters of a factory, or the parameters of a direct JIT kernel that the prelude does not annotate with `T.Tensor`. Each one takes its argument, or else its default. An unknown or repeated name, or a required parameter without an argument, is an error. The arguments are `Value`s and can contain Lean variables. `fun num_stages => p.bind [(`num_stages, .integer num_stages)]` is therefore a term in which `num_stages` stays free. Binding also substitutes the straight-line static assignments of the factory prelude and of the `prim_func` prelude. Assignments from `T.const`, `T.dynamic` and `T.empty`, tensor annotations and assertions stay in the program with the substitution applied. Binding fails closed rather than change meaning ([decisions on #787](https://github.com/VeriInfra-Lab/VeriTile-2/pull/787#issuecomment-7290177984)). Five cases are errors:

- a bound name that the body rebinds, writes, or uses as a buffer, callee or attribute base;
- a consumed value (an argument, a default or a substituted prelude value) that contains `T.const`, `T.dynamic` or `T.empty` anywhere, because each use would create a fresh dimension or tensor;
- a consumed value that refers to a name that the launch, a macro or the `prim_func` binds or writes. This includes loop and launch binders, layout-lambda coordinates, and the `prim_func`'s parameters and prelude declarations. For arguments and defaults it also includes a direct kernel's name and tensor parameters (#806). The kernel's name counts, as the `prim_func`'s name does; a factory's outer name does not. A prelude alias of a tensor parameter, such as `k = X`, still binds, as it does in the `prim_func` prelude;
- a prelude assignment to a name that an earlier binding refers to. This covers a re-declaration, including by tuple unpacking, and a reference before the declaration, where Python raises `NameError` ([re-review of #787](https://github.com/VeriInfra-Lab/VeriTile-2/pull/787#issuecomment-7293008410));
- a prelude assignment whose right-hand side reads an undefined local name, such as `n = n + 1` with `n` undefined (#823). Device-body identifier scoping stays outside `Program.accepted` and `Program.bind` and is checked during lowering.

Only the name's own earlier declaration is exempt. `M = T.const("M"); width = M` is accepted. A later `M = T.const("K")`, a launch `for M in T.Parallel(4)` that reads `width`, and `width = M` before `M`'s declaration are all rejected. A static branch fails with a reference to #90, which owns branch specialization and macro expansion ([coordinator decision Q3](https://github.com/VeriInfra-Lab/VeriTile-2/issues/84#issuecomment-7284845896)).

`Program.signature` reads a bound program. It returns the entry (`prim_func` or direct function), the symbolic dimensions declared by `T.const` or `T.dynamic` with their dtype (`int32` unless `dtype` is given), the tensor parameters in order, and the tensors created by `T.empty`. Each dimension is a literal or bound value (`Dim.static n`), a declared symbolic dimension (`Dim.dynamic name`), or an expression over them (#1297). A dimension expression admits `+`, `*`, `//` and `T.ceildiv`, and `math.ceil(a / b)` with static operands, as in the `fusedmoe` routed root's `M = math.ceil(group_sum / block_token) + group_count`. Static operands are evaluated with the scalar evaluator's guard: an operand or result outside signed int32 fails with `signed int32 overflow`, and a zero divisor with `integer division by zero`. `T.ceildiv` also checks `a + b - 1`, the intermediate that the pinned TVM `ceildiv` folds in int32. For int32 operands, Python's `math.ceil` of the float quotient equals the exact ceiling division, which is what the signature records. An expression with a symbolic operand stays symbolic (`Dim.add`, `Dim.mul`, `Dim.floorDiv`, `Dim.ceilDiv`); `math.ceil` with a symbolic operand is an error, and every other operator or call fails with the list of admitted forms. A `T.Tensor` annotation with a scalar shape, such as `T.Tensor(group_sum, dtype)` in the same root, has the one-dimensional shape `(group_sum,)`, as in the pinned [`TensorProxy.__call__`](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/proxy.py#L157-L164); a `T.empty` shape must still be a list or tuple. The dtype is one of the six admitted dtype values. An unbound name, an unsupported dtype, or a declaration string whose names do not match its binders is an error. The declaration string is split as the pinned Python does: at commas if it has one, else at whitespace runs if it has a space, else not at all. So `"m\tn"` is one name.

Both functions are structural, so a statement about a binding reduces by `rfl` with free `Nat` variables. A dimension expression with static operands is the exception: its overflow guard needs the values. Neither function decides admission. The public client states, for every `num_stages` and every block size, the complete bound GEMM skeleton and its signature. It also covers a factory whose `prim_func` uses outer parameters and `T.dynamic` dimensions of both dtypes, and the error cases. The GEMM skeleton follows root 8, with `num_stages` made an outer parameter. No pinned root has that parameter, so the skeleton is a hand-written regression sample. [Binding and signature](../VeriTile/TileLang/DSL/Params.lean) · [Public client](../tests/lean/TileLangParams.lean)

## Kernel context and allocations

`T.alloc_local` and `T.alloc_var` are admitted, in TileLang and TileScale mode alike, only as a top-level statement `name = T.alloc_…(…)` of the `with T.Kernel` body ([coordinator decision Q2 (a′), tier A](https://github.com/VeriInfra-Lab/VeriTile-2/issues/85#issuecomment-7299081750)). `T.alloc_local` takes two positional operands, or one and `dtype`. `T.alloc_var` takes one or two positional operands, or one and `init`. The pinned `alloc_var` reads a string after the dtype as a scope, not as an initializer. A string literal in that operand therefore fails admission, and so does a `scope` keyword. A name bound to a string in the prelude, as in `s = "local.var"` followed by `T.alloc_var(T.int32, s)`, is admitted, because admission does not resolve names. After binding, `Program.allocations` rejects the substituted string. The target must be a source identifier, and the operands must be admitted expressions. Inside a loop, branch, role, macro, the prelude or another operand, either call fails admission. #1323 admits `T.alloc_reducer` in TileLang mode under the same top-level rule, as `name = T.alloc_reducer(shape, dtype)` with optional `op=` and `replication=` keywords. Both keywords take string literals: `op` one of `sum`, `max`, `min`, `bitand`, `bitor` and `bitxor` (default `sum`), and `replication` `all` or `none`, which the pin allows only with `sum`, `max` and `min`. An `op` given positionally or as a name, an unknown keyword, a repeated keyword and TileScale mode fail admission; the TileScale pin's `alloc_reducer` is a different fragment buffer. The bitwise ops' integer-dtype requirement is not checked. `Program.allocations` records the `op` and `replication` and maps the reducer to its CTA's fragment space. `Program.reducerFinalizations` links each `T.finalize_reducer` call of the launch body to the reducer allocation its first operand names, and fails on a finalize in a macro or of any other operand. See the [reducer tests](../tests/lean/TileLangAlloc.lean). `T.alloc_tmem` remains one of the 27 exclusions (decision p, P2). The other allocation forms keep their A3.1 admission.

`Program.kernelContext` returns the grid extents, the launch binders and three thread extents of the single top-level launch. An int, list or tuple `threads=` is padded with 1 as in the pinned `_normalize_threads`. Each extent must be a positive literal after binding. Without `threads=` the extents are `[128, 1, 1]`, the default the CUDA dialect `Kernel` documents ([`tilelang/cuda/language/kernel.py` L33–36](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/cuda/language/kernel.py#L33-L36)). `tilelang.language` re-exports that `Kernel` ([`tilelang/language/__init__.py` L11–17](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/__init__.py#L11-L17)). Admitted root 2 relies on this default.

`Program.allocations` lists the allocations of the launch body in source order and maps each form to an S1 space. A space is fixed by the CTA `c` and, for thread-local memory, the thread `t`:

| Form | Pinned scope ([`allocate.py`](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/allocate.py)) | S1 space | Lifetime |
| --- | --- | --- | --- |
| `T.alloc_shared` | `shared.dyn` (`shared` for `bool`) | `shared c` | CTA |
| `T.alloc_fragment` | `local.fragment` | `fragment c` | CTA |
| `T.alloc_barrier` | `shared.barrier`; the arrive-count operand is kept | `barrier c` | CTA |
| `T.alloc_local` | `local`, "thread-private storage" | `local c t` | thread |
| `T.alloc_var` | `local.var`, one element; the optional `init` is kept | `local c t` (inferred from the scope) | thread |

Both functions fail closed: the following are errors and never acquire another meaning.

- An allocation outside a top-level statement of the launch body. This includes an `alloc_shared` nested in a loop, which admission accepts.
- A name that is allocated twice, or rebound by assignment, update, annotation or binder. An element write `x[0] = …` is not a rebinding.
- A TileScale `scope` other than `shared` or `shared.dyn`.
- A string `alloc_var` initializer after binding.
- An unknown or deferred allocation form.

Neither function decides admission.

`Allocation.read σ running reader a c t offset` reads cell `offset` of the allocation for thread `t` of CTA `c` from the S1 state `DistState`. If the space is not live for the given running threads (`Space.live`), the read fails with `notLive`. If `reader` may not access it, the read fails with `notAccessible`. Otherwise it returns `σ.cell` at the allocation's address. `Allocation.read_eq_ok_iff` states this; `Allocation.read_not_live` states the lifetime failure. The running threads are a parameter: #90's segment projection supplies them. The Dist step relation has no liveness premise; there a pending transfer into a space that is not live is a `Fault` ([#799](https://github.com/VeriInfra-Lab/VeriTile-2/issues/799), [DeliveryPremises.md](dist/DeliveryPremises.md)). [Allocations](../VeriTile/TileLang/DSL/Alloc.lean) · [Public client](../tests/lean/TileLangAlloc.lean)

## Loop forms

A3.5 ([#87](https://github.com/VeriInfra-Lab/VeriTile-2/issues/87)) admits these loop headers in iterator position, following [`tilelang/language/loop.py`](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/loop.py) at the pin. Operands are positional unless a keyword is named.

| Header | Operands | Binders |
| --- | --- | --- |
| `T.Serial`, `T.serial`, Python `range` | `stop`, `start, stop` or `start, stop, step` | 1 |
| `T.Vectorized`, `T.vectorized` | `stop` or `start, stop` | 1 |
| `T.Parallel` | 1 or 2 extents | one per extent |
| `T.Pipelined` | `stop` or `start, stop`, optionally with `num_stages` (default 0, as at the pin) | 1 |
| `T.Persistent` | a non-empty domain list, `wave_size`, `index`, and optionally `group_size` (positional or keyword) | one per domain entry |

Other keywords, such as `annotations`, `order`, `stage`, `coalesced_width` and `loop_layout`, fail admission. `T.Unroll` and `T.unroll` stay unadmitted. `Statement.loopForm` elaborates an admitted header to a `LoopForm`: a schedule and one range (`start`, `stop`, `step`) per binder. Bounds and annotations stay source values. The step's meaning (a negative step counts down; a zero step is an error of the pinned frontend) is not modelled here and belongs to A5 ([coordinator decision D1 (a), tier A](https://github.com/VeriInfra-Lab/VeriTile-2/issues/87#issuecomment-7525571723)). `T.Pipelined(n, num_stages=k)` therefore keeps `k` as the name `k`. `Program.loops` lists the loop forms of an admitted program. `LoopForm.parallelObligation?` is the hook on which A5.7 ([#101](https://github.com/VeriInfra-Lab/VeriTile-2/issues/101)) states non-interference; only `T.Parallel` loops carry it. `T.Pipelined` and `T.Persistent` keep `num_stages`, `wave_size`, `index` and `group_size` as markers for A5.8 ([#102](https://github.com/VeriInfra-Lab/VeriTile-2/issues/102)). `LoopForm.erasePipelining` replaces a pipelined schedule by a serial one over the same ranges and body. Persistent loops are not erased here, because one block's persistent loop does not visit the whole domain. The theorems that erasure preserves meaning belong to A5.8. `Program.evalExprThread` rejects every loop; `Program.lower` lowers only `range` with one literal operand. [Loop forms](../VeriTile/TileLang/DSL/Loops.lean) · [Tests](../tests/lean/TileLangLoops.lean)

## Tile operators

A3.6 ([#88](https://github.com/VeriInfra-Lab/VeriTile-2/issues/88)) admits the tile operators and annotations below as statements. `tileSignature?` in `Accepted.lean` records each pinned Python signature: the parameters in declaration order, the number required, and the leading parameters admission accepts. Operands bind as in Python. The positional operands come first, each later admitted parameter may be given by keyword once, and every required parameter must be bound. In TileLang mode, a keyword that names no parameter of the pinned signature is a **parse failure** of the quotation, for example `T.gemm(A, B, C, trans_A=True)`. A pinned parameter outside the admitted prefix, such as `mbar`, `batch`, `annotations`, `memory_order` or `disable_tma`, parses but fails admission. Other calls keep the general rule: an unknown keyword parses and fails admission.

| Operator | Pinned binding | Admitted parameters (required first) |
| --- | --- | --- |
| `T.copy` | [`cuda/language/copy_op.py` L19](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/cuda/language/copy_op.py#L19) | src, dst |
| `T.gemm` | [`cuda/language/gemm_op.py` L32](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/cuda/language/gemm_op.py#L32) | A, B, C; transpose_A, transpose_B, policy, clear_accum |
| `T.reduce_max`, `T.reduce_min`, `T.reduce_absmax` | [`cuda/language/reduce_op.py` L24, L45, L61](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/cuda/language/reduce_op.py#L24) | buffer, out; dim, clear |
| `T.reduce_sum` | [`language/reduce_op.py` L239](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/reduce_op.py#L239) | buffer, out; dim, clear |
| `T.reduce_abssum` | [`language/reduce_op.py` L271](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/reduce_op.py#L271) | buffer, out; dim |
| `T.finalize_reducer` | [`language/reduce_op.py` L443](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/reduce_op.py#L443) | reducer; dst |
| `T.cumsum` | [`language/scan_op.py` L88](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/scan_op.py#L88) | src; dst, dim, reverse |
| `T.fill`, `T.clear` | [`language/fill_op.py` L11, L48](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/fill_op.py#L11) | buffer, value; buffer |
| `T.atomic_add` | [`cuda/language/atomic.py` L12](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/cuda/language/atomic.py#L12) | dst, value |
| `T.atomic_max`, `T.atomic_min` | [`language/atomic.py` L39, L128](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/atomic.py#L39) | dst, value |
| `T.use_swizzle`, `T.annotate_layout` | [`language/annotations.py` L31, L69](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/annotations.py#L31) | panel_size; order, enable · layout_map |

`Statement.tileOp` elaborates an admitted call to a `TileOpCall`: the export as the contract name and each admitted parameter bound to its source operand, or `none` where the source leaves it to the pinned default. The meaning of each contract is supplied by the A5 tickets. `TileOpCall.erasable` marks `T.annotate_layout` and `T.use_swizzle`. The theorem that erasing them preserves meaning belongs to A5.8 ([#102](https://github.com/VeriInfra-Lab/VeriTile-2/issues/102)). `Program.tileOps` lists the contract calls of an admitted program. These signatures apply in TileLang mode only. TileScale mode keeps the fixed forms admitted before A3.6 (`T.clear`, `T.use_swizzle`, `T.annotate_layout`, `T.copy`, `T.fill`, `T.atomic_add` with its `dst_pe=` form, `T.reduce_sum`, `T.reduce_max` and `T.gemm`), because the TileScale pin's signatures differ: its `finalize_reducer(reducer, batch=1)` has no `dst`. `Program.tileOps` refuses a TileScale program. `T.tma_copy` and the barrier calls belong to A3.7 (#89). [Tile operators](../VeriTile/TileLang/DSL/TileOps.lean) · [Tests](../tests/lean/TileLangTileOps.lean)

### Contracts

A5.1 ([#95](https://github.com/VeriInfra-Lab/VeriTile-2/issues/95), unsigned) gives a `TileOpCall` its meaning through a `Contract`: the agent that runs it, a decidable precondition, read and write footprints, and an effect on `DistState`. The execution rule `Contract.run` fails (`none`) when the precondition fails and otherwise ends in the effect. A contract is an S3 segment (`Contract.segment`); `Contract.Sound` is footprint soundness of that segment, so the S3 frame lemma applies (`Contract.Sound.frame`). A `Library` maps an export to the builder of its contract; `TileOpCall.run` also fails for an export without an entry and for operands that do not resolve. A toy operator with a false precondition fails in every state; a toy operator with a true precondition succeeds and is sound. The statements A5.2, A5.3 and A5.5 prove are stubs in staging; A5.4 waits for the GPU batch, and the atomics of A5.6 are S3 communication events rather than contracts. [Contracts](../VeriTile/TileLang/Ops/Contract.lean) · [Staged statements](../VeriTile/Staging/TileLang/OpsSpec.lean)

## Synchronization syntax

The first part of A3.7 ([#89](https://github.com/VeriInfra-Lab/VeriTile-2/issues/89)) covers syntax and typed elaboration only. It maps no call to S2 events and gives none a meaning. The S2 mapping, the phase object of `T.sync_threads()`, and the rows and assumption they need wait for the owner's decision on #89. Admission adds these statements, with operands bound as in Python against `syncSignature?` in `Accepted.lean` (pinned `tilelang/language/builtin.py` L457–L973 and `copy_op.py` L232):

| Call | Admitted form |
| --- | --- |
| `T.sync_threads` | no operand, or both `barrier_id` and `arrive_count`; one operand alone fails admission, because no documentation gives it a reading |
| `T.named_barrier_arrive` | `barrier_id`, `thread_count` |
| `T.mbarrier_expect_tx` | `mbarrier`, `tx` |

`T.mbarrier_arrive`, `T.mbarrier_wait_parity` and `T.tma_copy` keep their A3.1 forms and static TMA checks (see [Lowering and asynchronous transfers](#lowering-and-asynchronous-transfers)). In TileLang mode, a keyword that names no parameter of the pinned signature of these six calls is a parse failure. `Statement.syncOp` reads a call into a `SyncOp`. Its operands stay source values, so the parity `((ko // num_stages) % num_stages) ^ 1` at line 30 of `example_warp_specialize_gemm_barrierpipe_stage2.py` is kept symbolic. The census transcription drops its redundant parentheses; the AST is the same. `Program.syncSteps` pairs each call with the operand of the innermost enclosing `T.ws(…)` role. [Synchronization](../VeriTile/TileLang/DSL/Sync.lean) · [Tests](../tests/lean/TileLangSync.lean)

## Scheduling-annotation erasure (first part)

A5.8 ([#102](https://github.com/VeriInfra-Lab/VeriTile-2/issues/102)) is in progress; four of its questions are open with the owner (what `T.Pipelined` with only `num_stages` means, the obligation on hand-written `order`/`stage` lists, `T.Persistent`, `T.use_swizzle`). This part holds under any answer, over abstract steps with a meaning supplied as a parameter. `runSteps_eq_of_perm`: two orderings of the same steps give the same result when every pair that they run in opposite order commutes. `pipelineSteps n k order stage` is the schedule that `order` and `stage` lists would give, placing step `(i, j)` by the key `(i + stage j, order j)`. It runs exactly the serial steps (`pipelineSteps_perm`), and with `order = [0, …, k-1]` and all stages 0 it is the serial loop (`pipelineSteps_identity`). `writeRead_pipelined_ne_serial` shows that a write-then-read pair with `stage = [1, 0]` gives a different result. `eraseAnnotateLayout` drops `T.annotate_layout` calls; erasing them preserves any meaning in which they are skips. Admission is unchanged: `order` and `stage` still fail admission. [Erasure](../VeriTile/TileLang/Erase.lean) · [Tests](../tests/lean/TileLangErase.lean)

## Lowering and asynchronous transfers

`Program.lower` specializes an admitted scalar/int32 fragment to an explicit launch and an actual `VeriTile.Triton.Kernel` whose body contains dependent `Triton.Op dtype shape` and `Triton.Stmt`. The public result also records the input tensor extents, result buffer, launch count and thread count. A direct kernel's `T.empty` output follows its parameters in the buffer list, as in the pinned frontend's `prim_func`. The public regression inspects actual core operands and writeback, and exercises nonlowerable inputs. Multi-dimensional indices, one-dimensional indices other than a literal or the launch binder, and scalar operators other than `+`, `-`, `*`, unary minus, `<` and `==` are outside `Program.lower`. The scalar evaluator `Program.evalExprThread` evaluates multi-dimensional indices, the int32 operators `//`, `%` and `^`, the six comparisons and short-circuit `and`/`or`; it rejects `/`, `**`, the remaining operators and floating operands. A lowering failure is a distinct result from a source admission failure. Symbolic allocations, GEMM, pipelining, TMA and floating arithmetic still require their corresponding frontend contracts. [Lowering](../VeriTile/TileLang/DSL/Lower.lean) · [Core client](../tests/lean/TileLangLower.lean)

T7 assigns #89 only global-to-shared `T.tma_copy` completed by an mbarrier. The pinned warp-specialized GEMM names the barrier on both copies, arrives on that barrier, and waits on its indexed phase in the consumer role. The source admission check requires a declared global tensor, a previously allocated shared destination, a barrier allocation, and matching indexed arrive and wait in the checked control flow. It follows pending copies across the producer and consumer roles, rejects lost bindings and rejects a completion on a different path or slot. This establishes a source pattern; #89 owns its hardware completion and ordering contract. A shared-to-global TMA would require a different ordering contract. There is no projection of an asynchronous transfer into a synchronous core copy. The arithmetic in the pinned parity expression remains literal. [Source check](../VeriTile/TileLang/DSL/Transfer.lean) · [Public transfer tests](../tests/lean/TileLangTransfer.lean) · [Pinned usage](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py#L30-L43)

### Two scalar evaluation paths

The admitted int32 scalar fragment has two executable meanings. They differ only when a signed int32 result leaves `[-2^31, 2^31)`. The difference is deliberate ([decision of record on #971](https://github.com/VeriInfra-Lab/VeriTile-2/issues/971#issuecomment-7401000789), option (a+)).

| Path | Entry points | On signed int32 overflow | Used by |
| --- | --- | --- | --- |
| [Scalar evaluator](../VeriTile/TileLang/DSL/Expr.lean) | `Program.evalExprThread`, `Expr.eval` | Fails with `signed int32 overflow` when the result of `+`, `-`, `*`, `//`, `%` or unary minus, including in a `+=`-style update, is out of range | [Expression tests](../tests/lean/TileLangExpr.lean), [differential test](../tests/lean/TileLangScalarPaths.lean) |
| [Lowering](../VeriTile/TileLang/DSL/Lower.lean) | `Program.lower` | Wraps: `+`, `-`, `*` and unary minus are computed on unbounded `Int`, then narrowed by [`Op.intToSigned 32`](../VeriTile/Triton/Core/SignedCast.lean), the two's-complement wrap of native int32 hardware | [Core client](../tests/lean/TileLangLower.lean), which runs the lowered kernel in the core interpreter and expects the wrap; [differential test](../tests/lean/TileLangScalarPaths.lean) |

Both paths reject an integer literal of `2^31` or more and read int32 buffer cells as signed int32. Where the evaluator succeeds, every intermediate value is already in int32 range, so the wrap in the lowered kernel is the identity and the two paths should agree. A [differential test](../tests/lean/TileLangScalarPaths.lean) runs both paths on `+`, `-`, `*` and unary minus, each with an in-range and an overflowing input. The lowered kernel, run in the core interpreter, writes the evaluator's value where the evaluator succeeds and the two's-complement wrap where it reports overflow. `Program.lower` rejects `//`, `%` and `+=`, so for these the test checks the evaluator's results and the rejection. A floor remainder cannot overflow, so `%` has no overflowing case. The test covers chosen inputs only; no theorem relates the two paths. For a reader of the theorems: no theorem, signed statement or frozen row mentions either path. A property of a lowered kernel holds under wrapping int32 arithmetic and does not show that the source program is free of overflow. A statement that needs the absence of overflow must assume that the evaluator succeeds.

## Trusted base for ingestion

- The five vendored fixture blobs at the pinned Git revision establish the input. Git blob identities cover the entire files, including comments and surrounding host code. [Inputs and attribution](../THIRD_PARTY_NOTICES.md#tilelang)
- The committed transcriber, CPython's `ast` and tokenizer, and its canonical Python printing are part of the ingestion trusted base. The forward check regenerates the exact committed Lean client bytes. The independent reverse pass reads the *actual* quoted text back, reconstructs Python, and compares its AST and canonical source to the selected source declarations. Whitespace and comments are normalized. A separate check prints the elaborated Lean `Program` of each imported root as Python and compares its CPython AST with the pinned declarations. Changing the reader’s `*=` operator therefore changes this second comparison even when the quotation text is byte-identical. [Typed-object printer](../tests/lean/TileLangTypedRoundTrip.lean) · [Transcriber](../scripts/transcribe_tilelang_roots.py) · [Bidirectional mutation checks](../scripts/test_transcribe_tilelang_roots.py)
- The source boundary omits outer host-autotuning decorators and host harnesses. The JIT decorator and options are retained. An earlier transcriber inserted a local `@T.macro` in roots 3 and 4. The transcriber selects original top-level helpers by calls to module-level functions in the current lexical scope. A local binding with the same name shadows the module function. Each selected helper must match the T2 form. This replaces the earlier macro rewrite and root-specific helper list. The round trip covers the selected original declarations and JIT options.
- The full export matrix generator follows the pinned facade, CUDA and common language modules and TVM gitlink. Its offline regeneration check pins the symbol universe used by the parser. [Generator and source reproduction](../scripts/generate_tilelang_surface.py)

## Pinned root audit

Run `python3 scripts/transcribe_tilelang_roots.py --check`, `python3 scripts/transcribe_tilelang_roots.py --check-typed` and `lake env lean tests/lean/TileLangPinnedRoots.lean`. All nine complete sources produce typed programs. Lean kernel proofs check all nine admission decisions, including the decimal and symbolic barrier cases. Seven pass admission. The two fused-MoE programs each contain two top-level launches, which T1 deliberately excludes. Their declarations remain intact as executable negative tests. [Pinned helper and call sites](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_bwd_bhsd.py#L121-L202)

| Census IDs | File and outer/body lines at pin | Factory shape and result | Git blob |
| --- | --- | --- | --- |
| 1–4 | [example_mha_bwd_bhsd.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_bwd_bhsd.py), 15–83 (22–81), 92–118 (99–116), 132–150 (139–148), 158–244 (166–242) | Nested, accepted 1–4 (3–4 use the pinned top-level helper) | `34e8fefc51bbcf64dc05d9d6e47f6e3ee3381102` |
| 5 | [example_mha_fwd_bhsd.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/flash_attention/example_mha_fwd_bhsd.py), 23–102 (34–100) | Nested, accepted | `4007365418b58f7c435244939025cc91a33d1c9f` |
| 6–7 | [example_fusedmoe_tilelang.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/fusedmoe/example_fusedmoe_tilelang.py), 12–88, 92–225 | Direct, both parsed; admission rejects two top-level kernels | `a8c78c7674b78a6589daf1c90b6c99dca4c61792` |
| 8 | [example_gemm.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/gemm/example_gemm.py), 6–26 | Direct, accepted | `b432ffd59e4173704ea820c78593a029a71e81ca` |
| 9 | [example_warp_specialize_gemm_barrierpipe_stage2.py](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py), 6–50 | Direct, accepted, including the source parity modulus | `a8010ca7cd95430d18317aa9b62800e4d5b0e9b6` |
