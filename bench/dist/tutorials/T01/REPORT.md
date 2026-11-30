# Tutorial 01 — distributed notify and wait

A producer stores a tile into a peer GPU's queue. The consumer copies it to its output and signals that the slot can be reused. In repetition `q`, the producer waits for `2*q` and publishes `2*q+1`. The consumer waits for `2*q+1` and publishes `2*q+2`. [Pinned original](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/01-distributed-notify-wait.py#L78-L148)

## Source defects and the Appendix A changes

| Defect | Original | Appendix A |
| --- | --- | --- |
| Device scope excludes the peer | Both waits use device scope on a flag also accessed from the peer GPU. CUDA device scope relates threads on one device in the same memory synchronization domain. The participants must fall in each other's synchronization scope. | Both waits specify system scope. System-scope atomicity of GPU memory also depends on the platform requirements in the CUDA guide. [Original](01-distributed-notify-wait.py#L88) · [Variant](01-distributed-notify-wait-fixed.py#L111) · [CUDA C++ memory model, scope and atomicity](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) |
| Consumer loads lack a release on the empty edge | After loading the old tile the consumer executes a CTA barrier and `libshmem_device.fence()`, then sets the empty flag. The barrier has local participants. The communication fence orders writes and supplies no release of the ordinary loads to the next producer. The producer can reuse a slot while the consumer is still reading it. | The variant inserts `__fence("acq_rel", "sys")` before notifying on both paths. Its intended empty-edge effect is to release the consumer's accesses before reuse. The project's W2 interpretation assigns no synchronization edge to this undocumented helper. [Original](01-distributed-notify-wait.py#L134) · [Variant](01-distributed-notify-wait-fixed.py#L162) · [Primitive sources, W2](../../../../documents/dist/PrimitiveSources.md#L984) |
| The producer's store address lacks the wait-token dependency | The producer consumes the token into `input_ptr`. Its remote store independently computes its address from `dl.symm_at(queue_ptr, peer_rank)` and offsets. The token dependency on the input load leaves the store address independent. | The variant also consumes the token into `remote_queue_ptr`, then uses that pointer to calculate the store address. [Original](01-distributed-notify-wait.py#L97) · [Variant](01-distributed-notify-wait-fixed.py#L120) |

## Source identity and replay

The original is byte-identical to the pinned tutorial. The variant is the output of Appendix A of the project's November 10 handoff. The source allocates FP32 data buffers and the pinned signal dtype is `torch.int64`. [Tutorial allocation](01-distributed-notify-wait.py#L159) · [Pinned signal dtype](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L572)

| Artifact | SHA-256 |
| --- | --- |
| Original | `e14944ca567312c74923e3fd5750301c3a6914a034f8c3c37d7c742dd384c913` |
| Appendix A patch | `220372dc483efa00f0cbaee83dfbe1337166821a83cfa641cc9764c2dfe6a050` |
| Patched file | `70bcc8e9831a1334685df455c598722065c9a67539bf5c8b1a69b1fa809875d2` |

From this directory, reconstruct the exact handoff patch, apply it to a clean copy, and compare the entire output.

```sh
set -eu
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
original=01-distributed-notify-wait.py
fixed=01-distributed-notify-wait-fixed.py
git diff --no-index --abbrev=7 -U1 -- "$original" "$fixed" > "$scratch/appendix.patch" || test "$?" -eq 1
cp "$original" "$scratch/"
(cd "$scratch" && echo "220372dc483efa00f0cbaee83dfbe1337166821a83cfa641cc9764c2dfe6a050  appendix.patch" | sha256sum -c - &&
 git apply --check appendix.patch && git apply appendix.patch)
cmp "$fixed" "$scratch/$fixed"
```

## Transcription status

Both Python files contain one top-level `@triton_dist.jit` function named `producer_consumer_kernel`. The complete quotations retain respectively 28 and 31 Python statements, including the final `else: pass`. Parsing the two quoted bodies as Python yields the identical statement AST in each case. [Kernels.lean](Kernels.lean)

The shared corpus inventory currently returns zero entries for each source. Explicitly selecting either function in the pair checker reports `expected one explicitly selected @triton.jit function`. With the public distributed and range/pass scopes open, both complete typed quotations report `pointer alias is rebound under runtime control flow`. Each body assigns the token-consuming result back to the incoming pointer inside a dynamic loop. A diagnostic-only copy using fresh alias names instead reaches `cannot determine tl.store destination dtype from the call signature` for a peer address. The two anonymous compile checks preserve the original bodies and their rejection without exporting placeholder kernels. Both typed bodies and both passing shared-gate records remain pending. [Correspondence handback](https://github.com/VeriInfra-Lab/VeriTile-2/issues/148#issuecomment-7285671865) · [Typed frontend handback](https://github.com/VeriInfra-Lab/VeriTile-2/issues/148#issuecomment-7286051127)

The existing two-round producer and consumer excerpts verify selected distributed events. Full fixed-variant correctness and liveness across schedules belong to the subsequent proof. [Excerpt client](../../../../tests/lean/dist/TritonDistFrontend.lean#L378) · [K-T01.2](https://github.com/VeriInfra-Lab/VeriTile-2/issues/149)
