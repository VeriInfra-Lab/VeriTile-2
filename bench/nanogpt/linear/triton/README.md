# nanoGPT Linear in Triton

The source implements forward with optional bias, dX, dW and db for contiguous row-major floating tensors. The leading axes flatten to token rows. W is stored as outputs × inputs. Each output program uses a masked power-of-two reduction tile; the Python launcher supports a reduction of at most 1,048,576 elements. Program and lane indices widen to signed 64-bit integers before offset multiplication, including the language-model head. The device source accumulates in fp32 and stores to the input dtype (fp32, bf16 or fp16). Bias-free forward never loads a bias tensor.

The four whole-grid theorems in `Grid.lean` use `Kernel.LaunchCorrect` and the independently defined finite sums in `../Spec.lean`. They construct a successful execution for every grid point, prove the single-cell footprints disjoint, and read the complete tensor from the merged memory. Their arithmetic domain is the real-valued dtype erasure of the actual device bodies. Both kernels have an explicit successful `toAlgorithm?` proof. For every source storage dtype, `sourceDot_math` and `sourceDb_math` give equality to the certified dtype-erased programs. The FP32, BF16 and FP16 interpreter comparisons exercise finite exactly representable data; they make no universal bitwise or error-bound claim.

The pretraining task statements at the two pins have no correctness proofs to import. The fixed sizes and embedded scales in those mathematical drafts differ from nanoGPT. These kernels and proofs are original. See [KernelMap, Linear and reuse audit](../../../../documents/nanogpt/KernelMap.md#3-linear), including the PyTorch contract and nanoGPT source lines pinned there.

From the repository root with its normal toolchain and Mathlib cache, build the proof dependencies and run the targeted check:

```sh
lake build Mathlib.Tactic VeriTile.Triton.DSL.CallSignature VeriTile.Triton.Float.Erasure VeriTile.Triton.Math.Reduction VeriTile.Triton.Semantics.MaskedReduction VeriTile.Triton.Launch.Composition VeriTile.Triton.Memory.Locality VeriTile.Triton.KernelLemmas.OffsetInjective
bash bench/nanogpt/linear/triton/check.sh
```

The check compares Python ASTs with all three quoted device paths and compiles the spec, source, four per-program and four whole-grid theorems, four executable-program negative witnesses, and a vocabulary output offset beyond signed int32. `Client.lean` checks a wrong bias, wrong W stride and independently missing contributions to dW and db.

Run the actual public Python launchers with Triton 3.5.1 and PyTorch installed:

```sh
TRITON_INTERPRET=1 python bench/nanogpt/linear/triton/test_linear.py -v
```

This compares both bias modes and all three gradients with PyTorch linear/autograd on rectangular, padded, single-token and empty dimensions. Without the interpreter option the same test runs on CUDA.
