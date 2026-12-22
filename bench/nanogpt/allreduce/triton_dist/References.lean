import bench.nanogpt.allreduce.triton_dist.References.OneShot
import bench.nanogpt.allreduce.triton_dist.References.OneShotTMA
import bench.nanogpt.allreduce.triton_dist.References.OneShotRepaired
import bench.nanogpt.allreduce.triton_dist.References.OneShotTMARepaired

/-! #2582. Source references only. No execution or equivalence claim.
Two one-shot entry points, both original and repaired. Under the stated BF16
signature, the expression tl.constexpr(input_ptr.dtype.element_ty.primitive_bitwidth)
in the element size and the TMA variant's tl.cast to input_ptr.dtype stop parsing.
The latter requires a literal Triton dtype. The controls do not reach the wait.
Other allreduce algorithms are outside the nanoGPT auto-selection in the report.
-/
