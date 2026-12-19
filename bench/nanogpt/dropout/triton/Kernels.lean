import VeriTile.Triton.DSL.IntegerCallArguments

/-! Typed Triton quotations of the three project-authored `@triton.jit` kernels
in `bench/nanogpt/dropout/triton/dropout.py`:
- `dropout_forward_kernel`
- `dropout_backward_kernel`
- `dropout_backward_shifted_kernel` (negative control using `offsets + 1`)

Verified against `dropout.py` by
`python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/dropout/triton --check`. -/
namespace VeriTile.Bench.NanoGPT.Dropout.Triton.Source

open VeriTile.Triton

def forwardSignature : CallSignature where
  pointers := [("x_ptr", .fp32), ("out_ptr", .fp32)]
  scalars := [("n_elements", .integer), ("p", .fp32), ("seed", .integer)]
  constexpr := ["BLOCK_SIZE"]
  readPorts := ["x_ptr"]
  writePorts := ["out_ptr"]

def backwardSignature : CallSignature where
  pointers := [("dy_ptr", .fp32), ("dx_ptr", .fp32)]
  scalars := [("n_elements", .integer), ("p", .fp32), ("seed", .integer)]
  constexpr := ["BLOCK_SIZE"]
  readPorts := ["dy_ptr"]
  writePorts := ["dx_ptr"]

def runtimeForwardKernel (x_ptr out_ptr : RegionName)
    (n_elements : Nat) (seed : IntegerArgument) (BLOCK_SIZE : Nat)
    (hBlock : Random.ArangeSizeDomain BLOCK_SIZE) : ComputeKernel :=
  with_triton_call forwardSignature call_args [n_elements := n_elements]
    integer_args [seed := seed] arange_args [BLOCK_SIZE := hBlock] in triton {
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    random = tl.rand(seed, offsets)
    x_keep = random > p
    output = tl.where(x_keep, x / (1 - p), 0.0)
    tl.store(out_ptr + offsets, output, mask=mask)
  }

def runtimeBackwardKernel (dy_ptr dx_ptr : RegionName)
    (n_elements : Nat) (seed : IntegerArgument) (BLOCK_SIZE : Nat)
    (hBlock : Random.ArangeSizeDomain BLOCK_SIZE) : ComputeKernel :=
  with_triton_call backwardSignature call_args [n_elements := n_elements]
    integer_args [seed := seed] arange_args [BLOCK_SIZE := hBlock] in triton {
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    dy = tl.load(dy_ptr + offsets, mask=mask)
    random = tl.rand(seed, offsets)
    x_keep = random > p
    dx = tl.where(x_keep, dy / (1 - p), 0.0)
    tl.store(dx_ptr + offsets, dx, mask=mask)
  }

def runtimeBackwardShiftedKernel (dy_ptr dx_ptr : RegionName)
    (n_elements : Nat) (seed : IntegerArgument) (BLOCK_SIZE : Nat)
    (hBlock : Random.ArangeSizeDomain BLOCK_SIZE) : ComputeKernel :=
  with_triton_call backwardSignature call_args [n_elements := n_elements]
    integer_args [seed := seed] arange_args [BLOCK_SIZE := hBlock] in triton {
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    dy = tl.load(dy_ptr + offsets, mask=mask)
    random = tl.rand(seed, offsets + 1)
    x_keep = random > p
    dx = tl.where(x_keep, dy / (1 - p), 0.0)
    tl.store(dx_ptr + offsets, dx, mask=mask)
  }

/-- Bind host dropout probability `p` in the FP32 scalar argument channel. -/
noncomputable def probabilityArgument (p : ℝ) : ScalarArgument :=
  ScalarArgument.fp32 "p" p

/-- Forward dropout kernel with `p` bound as an FP32 runtime scalar argument. -/
noncomputable def forwardKernel (x_ptr out_ptr : RegionName)
    (n_elements : Nat) (p : ℝ) (seed : IntegerArgument) (BLOCK_SIZE : Nat)
    (hBlock : Random.ArangeSizeDomain BLOCK_SIZE) : ComputeKernel :=
  (runtimeForwardKernel x_ptr out_ptr n_elements seed BLOCK_SIZE hBlock).withScalarArguments
    [probabilityArgument p]

/-- Backward dropout kernel with `p` bound as an FP32 runtime scalar argument. -/
noncomputable def backwardKernel (dy_ptr dx_ptr : RegionName)
    (n_elements : Nat) (p : ℝ) (seed : IntegerArgument) (BLOCK_SIZE : Nat)
    (hBlock : Random.ArangeSizeDomain BLOCK_SIZE) : ComputeKernel :=
  (runtimeBackwardKernel dy_ptr dx_ptr n_elements seed BLOCK_SIZE hBlock).withScalarArguments
    [probabilityArgument p]

/-- Shifted-offset backward dropout kernel (negative control) with `p` bound as
an FP32 runtime scalar argument. -/
noncomputable def backwardShiftedKernel (dy_ptr dx_ptr : RegionName)
    (n_elements : Nat) (p : ℝ) (seed : IntegerArgument) (BLOCK_SIZE : Nat)
    (hBlock : Random.ArangeSizeDomain BLOCK_SIZE) : ComputeKernel :=
  (runtimeBackwardShiftedKernel dy_ptr dx_ptr n_elements seed BLOCK_SIZE hBlock).withScalarArguments
    [probabilityArgument p]

/-- Mathematical integer value carried by an `IntegerArgument`. -/
def seedInt : IntegerArgument → Int
  | .i32 s | .i64 s => s
  | .u32 s | .u64 s => Int.ofNat s

/-- Source integer ABI type of an `IntegerArgument`. -/
def seedType : IntegerArgument → Random.IntegerType
  | .i32 _ => .i32
  | .i64 _ => .i64
  | .u32 _ => .u32
  | .u64 _ => .u64

/-- Domain validity of an `IntegerArgument` under its declared Triton ABI width. -/
def seedValid (seed : IntegerArgument) : Prop :=
  (seedType seed).inRange (seedInt seed) = Bool.true

/-- Ceiling division matching `triton.cdiv(n_elements, block_size)`. -/
def gridCount (n_elements block_size : Nat) : Nat :=
  (n_elements + block_size - 1) / block_size

end VeriTile.Bench.NanoGPT.Dropout.Triton.Source
