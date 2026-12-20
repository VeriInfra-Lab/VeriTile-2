import VeriTile.TileLang.Erase

/-! #1551 (#102 Q4 (b)): meaning of `T.use_swizzle` in a grid-level TileLang semantics.
Signed by the owner (owner list 59 item 2, 2026-12-20): `mem_gridBlocks`, `gridBlocks_nodup`,
`swizzledBlocks_perm`, `runGrid_swizzled_eq_of_disjointFootprints` and the definition roots
`SwizzleConfig.ofCall?` and `eraseUseSwizzle`, proved on the sequential grid model (blocks in
order, atomic). Not modelled: real concurrent block execution, the cluster variants
(`*WithCluster`) and 32-bit `unsigned int` overflow (the model uses unbounded `Nat`).
Every other statement in this module is unsigned.

Pinned TileLang sources at `tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`:
* `tilelang/language/annotations.py:31-43`:
  `use_swizzle(panel_size: int, order: str = "row", enable: bool = True)` maps
  `"row"` -> `"rasterization2DRow"`, `"column"` -> `"rasterization2DColumn"`,
  `"mlx"` -> `"rasterization2DMLX"` (else raises `ValueError`); returns `None` (plain skip)
  when `not enable`, otherwise attaches the `"threadblock_swizzle_pattern"` attribute with
  `(device_func, panel_size)`.
* `src/cuda/codegen/codegen_cuda.cc:5305-5345` and `src/rocm/codegen/codegen_hip.cc:2090-2119`:
  checks `ICHECK(!func_name.empty() && panel_size > 0)` and emits
  `const dim3 blockIdx = tl::<func_name><panel_size>();` shadowing `blockIdx` for the body.
  Only `"rasterization2DRow"` and `"rasterization2DColumn"` are supported on CUDA/HIP;
  `"rasterization2DMLX"` is Metal-only (`src/metal/codegen/codegen_metal.cc:512-580`), and
  cluster-swizzle (`*WithCluster`, selected when X-only `cluster_dims` is set) is separate.
* `src/tl_templates/cuda/threadblock_swizzle.h:7-45` (and `src/tl_templates/hip/threadblock_swizzle.h`):
  exact integer formulas for `rasterization2DRow` and `rasterization2DColumn`.
* `examples/fusedmoe/example_fusedmoe_tilelang.py` L55, L80, L153, L198 call `T.use_swizzle(10)`
  (`panel_size = 10`, default `order = "row"`, default `enable = true`).

Semantics and erasure:
* `rasterization2DRow` and `rasterization2DColumn` are bijections on in-bounds `BlockIdx`
  values for every non-empty `GridDim` and `0 < panelWidth` (witnessed by explicit inverses
  `unswizzle2DRow` and `unswizzle2DColumn`).
* `swizzledBlocks cfg g` is therefore a permutation of `gridBlocks g` whenever `g.NonEmpty`
  and `cfg.Valid` (`cfg.enable = false ∨ 0 < cfg.panelSize`), and equals `gridBlocks g`
  unconditionally when `cfg.enable = false`.
* Over grid-level execution `runGrid`, erasing `T.use_swizzle` preserves the result
  unconditionally when `enable = false`, and under `BlockIndependent` (or `DisjointFootprints`)
  when `enable = true`. Without block independence, swizzling can change the final state
  (e.g. the negative witness in the tests).
* **Placement premise:** CUDA/HIP codegen shadows `blockIdx` only for the body of the
  `threadblock_swizzle_pattern` attribute (`VisitStmt(op->body)`). Because `runGrid` passes a
  single swizzled coordinate `b` to every call of a block and `eraseUseSwizzle_runGrid_ofCall`
  takes a single `cfg`, this model is faithful when the kernel has one `T.use_swizzle` call and
  that call precedes every statement that reads `bx` or `by` (all four `fusedmoe` sites at
  `examples/fusedmoe/example_fusedmoe_tilelang.py` L55, L80, L153, L198 satisfy this, with only
  allocations preceding the call). -/
namespace VeriTile.TileLang.UseSwizzle

open VeriTile.TileLang

/-- 3D threadblock grid dimensions (`gridDim.x`, `gridDim.y`, `gridDim.z`). -/
structure GridDim where
  gx : Nat
  gy : Nat
  gz : Nat
  deriving Repr, BEq, DecidableEq, Inhabited

/-- 3D threadblock coordinates (`blockIdx.x`, `blockIdx.y`, `blockIdx.z`). -/
structure BlockIdx where
  bx : Nat
  by_ : Nat
  bz : Nat
  deriving Repr, BEq, DecidableEq, Inhabited

/-- A threadblock coordinate lies strictly within the launch grid. -/
def GridDim.InBounds (g : GridDim) (b : BlockIdx) : Prop :=
  b.bx < g.gx ∧ b.by_ < g.gy ∧ b.bz < g.gz

instance (g : GridDim) (b : BlockIdx) : Decidable (g.InBounds b) :=
  inferInstanceAs (Decidable (b.bx < g.gx ∧ b.by_ < g.gy ∧ b.bz < g.gz))

/-- Every axis of the launch grid has positive extent. -/
def GridDim.NonEmpty (g : GridDim) : Prop :=
  0 < g.gx ∧ 0 < g.gy ∧ 0 < g.gz

instance (g : GridDim) : Decidable g.NonEmpty :=
  inferInstanceAs (Decidable (0 < g.gx ∧ 0 < g.gy ∧ 0 < g.gz))

/-- CUDA/HIP 2D threadblock rasterization orders (`"mlx"` is Metal-only). -/
inductive SwizzleOrder where
  | row
  | column
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Decoded parameters of `T.use_swizzle(panel_size, order="row", enable=True)`. -/
structure SwizzleConfig where
  panelSize : Nat
  order : SwizzleOrder := .row
  enable : Bool := true
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Matches `ICHECK(panel_size > 0)` in CUDA/HIP codegen when enabled; when `enable = false`,
`use_swizzle` returns `None` as a skip regardless of `panel_size`. -/
def SwizzleConfig.Valid (cfg : SwizzleConfig) : Prop :=
  cfg.enable = false ∨ 0 < cfg.panelSize

instance (cfg : SwizzleConfig) : Decidable cfg.Valid :=
  inferInstanceAs (Decidable (cfg.enable = false ∨ 0 < cfg.panelSize))

private def decodeOrder? : Option Value → Option SwizzleOrder
  | none => some .row
  | some (.string "row") => some .row
  | some (.string "column") => some .column
  | _ => none

private def decodeEnable? : Option Value → Option Bool
  | none => some true
  | some (.boolean b) => some b
  | _ => none

/-- Decode an elaborated `T.use_swizzle` contract call into a `SwizzleConfig`.
Applies the pinned Python defaults (`order = "row"`, `enable = true`) and rejects non-CUDA/HIP
orders (including Metal-only `"mlx"`) as well as `enable = true` with `panel_size = 0`. -/
def SwizzleConfig.ofCall? (c : TileOpCall) : Option SwizzleConfig :=
  if c.contract != `T.use_swizzle then none
  else match c.operand? `panel_size, decodeOrder? (c.operand? `order), decodeEnable? (c.operand? `enable) with
    | some (.integer n), some order, some enable =>
      if !enable || 0 < n then some ⟨n, order, enable⟩ else none
    | _, _, _ => none

theorem SwizzleConfig.ofCall?_valid {c : TileOpCall} {cfg : SwizzleConfig}
    (h : SwizzleConfig.ofCall? c = some cfg) : cfg.Valid := by
  unfold SwizzleConfig.ofCall? at h
  split at h
  · cases h
  · split at h
    · split at h
      · rename_i hcond
        injection h with hcfg
        subst hcfg
        simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hcond
        exact hcond
      · cases h
    · cases h

/-! ### Exact 2D threadblock rasterization and inverses -/

/-- Ceiling division `(a + b - 1) / b` from `src/tl_templates/cuda/threadblock_swizzle.h:7`. -/
def ceilDiv (a b : Nat) : Nat :=
  (a + b - 1) / b

/-- Exact transcription of `tl::rasterization2DRow<panelWidth>()`
(`src/tl_templates/cuda/threadblock_swizzle.h:11-27`). -/
def rasterization2DRow (panelWidth : Nat) (g : GridDim) (b : BlockIdx) : BlockIdx :=
  let blockIdx := b.bx + b.by_ * g.gx
  let gridSize := g.gx * g.gy
  let panelSize := panelWidth * g.gx
  let panelOffset := blockIdx % panelSize
  let panelIdx := blockIdx / panelSize
  let totalPanel := ceilDiv gridSize panelSize
  let stride :=
    if panelIdx + 1 < totalPanel then panelWidth
    else (gridSize - panelIdx * panelSize) / g.gx
  let colIdx :=
    if panelIdx % 2 == 1 then g.gx - 1 - panelOffset / stride
    else panelOffset / stride
  let rowIdx := panelOffset % stride + panelIdx * panelWidth
  ⟨colIdx, rowIdx, b.bz⟩

/-- Exact transcription of `tl::rasterization2DColumn<panelWidth>()`
(`src/tl_templates/cuda/threadblock_swizzle.h:29-45`). -/
def rasterization2DColumn (panelWidth : Nat) (g : GridDim) (b : BlockIdx) : BlockIdx :=
  let blockIdx := b.bx + b.by_ * g.gx
  let gridSize := g.gx * g.gy
  let panelSize := panelWidth * g.gy
  let panelOffset := blockIdx % panelSize
  let panelIdx := blockIdx / panelSize
  let totalPanel := ceilDiv gridSize panelSize
  let stride :=
    if panelIdx + 1 < totalPanel then panelWidth
    else (gridSize - panelIdx * panelSize) / g.gy
  let rowIdx :=
    if panelIdx % 2 == 1 then g.gy - 1 - panelOffset / stride
    else panelOffset / stride
  let colIdx := panelOffset % stride + panelIdx * panelWidth
  ⟨colIdx, rowIdx, b.bz⟩

/-- Explicit inverse of `rasterization2DRow` on in-bounds coordinates. -/
def unswizzle2DRow (panelWidth : Nat) (g : GridDim) (b : BlockIdx) : BlockIdx :=
  let panelIdx := b.by_ / panelWidth
  let v := b.by_ % panelWidth
  let gridSize := g.gx * g.gy
  let panelSize := panelWidth * g.gx
  let totalPanel := ceilDiv gridSize panelSize
  let stride :=
    if panelIdx + 1 < totalPanel then panelWidth
    else (gridSize - panelIdx * panelSize) / g.gx
  let u := if panelIdx % 2 == 1 then g.gx - 1 - b.bx else b.bx
  let panelOffset := u * stride + v
  let blockIdx := panelIdx * panelSize + panelOffset
  ⟨blockIdx % g.gx, blockIdx / g.gx, b.bz⟩

/-- Explicit inverse of `rasterization2DColumn` on in-bounds coordinates. -/
def unswizzle2DColumn (panelWidth : Nat) (g : GridDim) (b : BlockIdx) : BlockIdx :=
  let panelIdx := b.bx / panelWidth
  let v := b.bx % panelWidth
  let gridSize := g.gx * g.gy
  let panelSize := panelWidth * g.gy
  let totalPanel := ceilDiv gridSize panelSize
  let stride :=
    if panelIdx + 1 < totalPanel then panelWidth
    else (gridSize - panelIdx * panelSize) / g.gy
  let u := if panelIdx % 2 == 1 then g.gy - 1 - b.by_ else b.by_
  let panelOffset := u * stride + v
  let blockIdx := panelIdx * panelSize + panelOffset
  ⟨blockIdx % g.gx, blockIdx / g.gx, b.bz⟩

/-- Block-coordinate remapping induced by `T.use_swizzle`: identity when `enable = false`. -/
def swizzleBlock (cfg : SwizzleConfig) (g : GridDim) (b : BlockIdx) : BlockIdx :=
  if !cfg.enable then b
  else match cfg.order with
    | .row => rasterization2DRow cfg.panelSize g b
    | .column => rasterization2DColumn cfg.panelSize g b

/-- Explicit inverse of `swizzleBlock` on in-bounds coordinates. -/
def unswizzleBlock (cfg : SwizzleConfig) (g : GridDim) (b : BlockIdx) : BlockIdx :=
  if !cfg.enable then b
  else match cfg.order with
    | .row => unswizzle2DRow cfg.panelSize g b
    | .column => unswizzle2DColumn cfg.panelSize g b

theorem swizzleBlock_disabled {cfg : SwizzleConfig} (h : cfg.enable = false)
    (g : GridDim) (b : BlockIdx) : swizzleBlock cfg g b = b := by
  simp [swizzleBlock, h]

/-! ### Arithmetic helpers for the bijection proofs -/

private theorem linear_lt {bx by_ gx gy : Nat} (hx : bx < gx) (hy : by_ < gy) :
    bx + by_ * gx < gx * gy := by
  have h1 : (by_ + 1) * gx ≤ gy * gx := Nat.mul_le_mul_right gx hy
  rw [Nat.add_mul, Nat.one_mul] at h1
  rw [Nat.mul_comm gx gy]
  omega

private theorem ceilDiv_mul_right {a b m : Nat} (hb : 0 < b) (hm : 0 < m) :
    ceilDiv (a * m) (b * m) = ceilDiv a b := by
  unfold ceilDiv
  have hbm : 0 < b * m := Nat.mul_pos hb hm
  let t := (a + b - 1) / b
  have hlo_b : t * b ≤ a + b - 1 := by
    rw [Nat.mul_comm]; exact Nat.mul_div_le (a + b - 1) b
  have hhi_b : a + b - 1 < (t + 1) * b := by
    have := Nat.lt_mul_div_succ (a + b - 1) hb
    rw [Nat.mul_comm] at this
    exact this
  have hlo : t * (b * m) ≤ a * m + b * m - 1 := by
    have h1 : t * b * m ≤ (a + b - 1) * m := Nat.mul_le_mul_right m hlo_b
    have h2 : (a + b - 1) * m + m = a * m + b * m := by
      have : a + b - 1 + 1 = a + b := by omega
      calc (a + b - 1) * m + m = (a + b - 1 + 1) * m := by rw [Nat.add_mul, Nat.one_mul]
        _ = (a + b) * m := by rw [this]
        _ = a * m + b * m := Nat.add_mul a b m
    rw [← Nat.mul_assoc]
    omega
  have hhi : a * m + b * m - 1 < (t + 1) * (b * m) := by
    have h1 : (a + b - 1 + 1) ≤ (t + 1) * b := hhi_b
    have h2 : (a + b) * m ≤ (t + 1) * b * m := by
      have : a + b - 1 + 1 = a + b := by omega
      rw [this] at h1
      exact Nat.mul_le_mul_right m h1
    rw [Nat.add_mul] at h2
    rw [← Nat.mul_assoc]
    omega
  have hge : t ≤ (a * m + b * m - 1) / (b * m) := by
    rw [Nat.le_div_iff_mul_le hbm]
    exact hlo
  have hlt : (a * m + b * m - 1) / (b * m) < t + 1 := by
    rw [Nat.div_lt_iff_lt_mul hbm]
    exact hhi
  omega

private theorem stride_eq_min {pw a m q : Nat} (hpw : 0 < pw) (hm : 0 < m) (hq : q * pw < a) :
    (if q + 1 < ceilDiv (a * m) (pw * m) then pw else (a * m - q * (pw * m)) / m) =
      min pw (a - q * pw) := by
  rw [ceilDiv_mul_right hpw hm]
  have hsub : (a * m - q * (pw * m)) / m = a - q * pw := by
    rw [← Nat.mul_assoc, ← Nat.sub_mul, Nat.mul_div_cancel _ hm]
  rw [hsub]
  unfold ceilDiv
  split
  · rename_i hlt
    have hle : (q + 2) * pw ≤ a + pw - 1 := by
      have h1 : q + 1 + 1 ≤ (a + pw - 1) / pw := hlt
      exact (Nat.le_div_iff_mul_le hpw).mp h1
    rw [Nat.add_mul] at hle
    have : pw ≤ a - q * pw := by omega
    exact (Nat.min_eq_left this).symm
  · rename_i hnlt
    have hlt : (a + pw - 1) / pw < q + 2 := by omega
    have hmul : a + pw - 1 < (q + 2) * pw := (Nat.div_lt_iff_lt_mul hpw).mp hlt
    rw [Nat.add_mul] at hmul
    have : a - q * pw ≤ pw := by omega
    exact (Nat.min_eq_right this).symm

private theorem serpentine_lt {bound q u : Nat} (hu : u < bound) :
    (if q % 2 == 1 then bound - 1 - u else u) < bound := by
  split <;> omega

private theorem serpentine_invol {bound q u : Nat} (hu : u < bound) :
    (if q % 2 == 1 then bound - 1 - (if q % 2 == 1 then bound - 1 - u else u)
     else (if q % 2 == 1 then bound - 1 - u else u)) = u := by
  by_cases h : (q % 2 == 1) = true
  · simp only [h, ↓reduceIte]; omega
  · simp only [h, Bool.false_eq_true, ↓reduceIte]

private theorem panel_mul_lt_of_div {k pw m a : Nat} (hk : k < a * m) :
    (k / (pw * m)) * pw < a := by
  have h1 : (k / (pw * m)) * (pw * m) ≤ k := by
    rw [Nat.mul_comm]; exact Nat.mul_div_le k (pw * m)
  have h2 : ((k / (pw * m)) * pw) * m < a * m := by
    rw [Nat.mul_assoc]; exact Nat.lt_of_le_of_lt h1 hk
  exact Nat.lt_of_mul_lt_mul_right h2

private theorem panelOffset_lt_stride_mul {k pw m a : Nat}
    (hpw : 0 < pw) (hm : 0 < m) (hk : k < a * m) :
    k % (pw * m) < min pw (a - (k / (pw * m)) * pw) * m := by
  have hpos : 0 < pw * m := Nat.mul_pos hpw hm
  have hmod : k % (pw * m) < pw * m := Nat.mod_lt k hpos
  have hdiv : (k / (pw * m)) * (pw * m) + k % (pw * m) = k := by
    rw [Nat.mul_comm (k / (pw * m)), Nat.div_add_mod]
  have hrem : k % (pw * m) < (a - (k / (pw * m)) * pw) * m := by
    rw [Nat.sub_mul, Nat.mul_assoc]
    omega
  by_cases hle : pw ≤ a - (k / (pw * m)) * pw
  · rw [Nat.min_eq_left hle]; exact hmod
  · rw [Nat.min_eq_right (Nat.le_of_not_le hle)]; exact hrem

private theorem min_pos {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < min a b := by
  omega

private theorem div_mul_add_mod_eq {x s : Nat} : (x / s) * s + x % s = x := by
  rw [Nat.mul_comm, Nat.div_add_mod]

private theorem mod_add_div_mul {v q pw : Nat} (hv : v < pw) :
    (v + q * pw) / pw = q ∧ (v + q * pw) % pw = v := by
  have hpw : 0 < pw := Nat.lt_of_le_of_lt (Nat.zero_le v) hv
  constructor
  · rw [Nat.add_mul_div_right _ _ hpw, Nat.div_eq_of_lt hv, Nat.zero_add]
  · rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hv]

private theorem mul_add_div_mod {u v s : Nat} (hv : v < s) :
    (u * s + v) / s = u ∧ (u * s + v) % s = v := by
  rw [Nat.add_comm]
  exact mod_add_div_mul hv

private theorem mul_comm_add_div_mod {q r ps : Nat} (hr : r < ps) :
    (q * ps + r) / ps = q ∧ (q * ps + r) % ps = r :=
  mul_add_div_mod hr

/-! ### Bijection theorems for `rasterization2DRow` -/

theorem rasterization2DRow_inBounds {pw : Nat} {g : GridDim} {b : BlockIdx}
    (hpw : 0 < pw) (hg : g.NonEmpty) (hb : g.InBounds b) :
    g.InBounds (rasterization2DRow pw g b) := by
  obtain ⟨hgx, hgy, hgz⟩ := hg
  obtain ⟨hbx, hby, hbz⟩ := hb
  unfold rasterization2DRow
  dsimp only
  let k := b.bx + b.by_ * g.gx
  have hk : k < g.gy * g.gx := by rw [Nat.mul_comm]; exact linear_lt hbx hby
  let q := k / (pw * g.gx)
  let r := k % (pw * g.gx)
  have hq : q * pw < g.gy := panel_mul_lt_of_div hk
  have hstr : (if q + 1 < ceilDiv (g.gx * g.gy) (pw * g.gx) then pw
      else (g.gx * g.gy - q * (pw * g.gx)) / g.gx) = min pw (g.gy - q * pw) := by
    rw [Nat.mul_comm g.gx g.gy]; exact stride_eq_min hpw hgx hq
  change g.InBounds ⟨if q % 2 == 1 then g.gx - 1 - r / _ else r / _, r % _ + q * pw, b.bz⟩
  rw [hstr]
  let s := min pw (g.gy - q * pw)
  have hs : 0 < s := min_pos hpw (by omega)
  have hr : r < s * g.gx := panelOffset_lt_stride_mul hpw hgx hk
  have hu : r / s < g.gx := by
    rw [Nat.div_lt_iff_lt_mul hs, Nat.mul_comm]; exact hr
  have hv : r % s < s := Nat.mod_lt r hs
  refine ⟨serpentine_lt hu, ?_, hbz⟩
  change r % s + q * pw < g.gy
  have hle : s ≤ g.gy - q * pw := Nat.min_le_right _ _
  omega

theorem unswizzle2DRow_inBounds {pw : Nat} {g : GridDim} {b : BlockIdx}
    (hpw : 0 < pw) (hg : g.NonEmpty) (hb : g.InBounds b) :
    g.InBounds (unswizzle2DRow pw g b) := by
  obtain ⟨hgx, hgy, hgz⟩ := hg
  obtain ⟨hbx, hby, hbz⟩ := hb
  unfold unswizzle2DRow
  dsimp only
  let q := b.by_ / pw
  let v := b.by_ % pw
  have hq : q * pw < g.gy := by
    have h1 : q * pw ≤ b.by_ := by rw [Nat.mul_comm]; exact Nat.mul_div_le b.by_ pw
    omega
  have hstr : (if q + 1 < ceilDiv (g.gx * g.gy) (pw * g.gx) then pw
      else (g.gx * g.gy - q * (pw * g.gx)) / g.gx) = min pw (g.gy - q * pw) := by
    rw [Nat.mul_comm g.gx g.gy]; exact stride_eq_min hpw hgx hq
  change g.InBounds ⟨(q * (pw * g.gx) + ((if q % 2 == 1 then g.gx - 1 - b.bx else b.bx) * _ + v)) % g.gx,
    (q * (pw * g.gx) + ((if q % 2 == 1 then g.gx - 1 - b.bx else b.bx) * _ + v)) / g.gx, b.bz⟩
  rw [hstr]
  let s := min pw (g.gy - q * pw)
  have hv_lt : v < s := by
    have h1 : v < pw := Nat.mod_lt b.by_ hpw
    have h2 : q * pw + v = b.by_ := div_mul_add_mod_eq
    omega
  let u := if q % 2 == 1 then g.gx - 1 - b.bx else b.bx
  have hu : u < g.gx := serpentine_lt hbx
  have hpo : u * s + v < s * g.gx := by
    have h1 : (u + 1) * s ≤ g.gx * s := Nat.mul_le_mul_right s hu
    rw [Nat.add_mul, Nat.one_mul] at h1
    rw [Nat.mul_comm s g.gx]
    omega
  have hbi : q * (pw * g.gx) + (u * s + v) < g.gy * g.gx := by
    have hs_le : q * pw + s ≤ g.gy := by omega
    have h1 : (q * pw + s) * g.gx ≤ g.gy * g.gx := Nat.mul_le_mul_right g.gx hs_le
    rw [Nat.add_mul, Nat.mul_assoc] at h1
    omega
  refine ⟨Nat.mod_lt _ hgx, ?_, hbz⟩
  rw [Nat.div_lt_iff_lt_mul hgx]
  exact hbi

theorem unswizzle2DRow_rasterization2DRow {pw : Nat} {g : GridDim} {b : BlockIdx}
    (hpw : 0 < pw) (hg : g.NonEmpty) (hb : g.InBounds b) :
    unswizzle2DRow pw g (rasterization2DRow pw g b) = b := by
  obtain ⟨hgx, hgy, hgz⟩ := hg
  obtain ⟨hbx, hby, hbz⟩ := hb
  let k := b.bx + b.by_ * g.gx
  have hk : k < g.gy * g.gx := by rw [Nat.mul_comm]; exact linear_lt hbx hby
  let q := k / (pw * g.gx)
  let r := k % (pw * g.gx)
  have hq : q * pw < g.gy := panel_mul_lt_of_div hk
  have hstr : (if q + 1 < ceilDiv (g.gx * g.gy) (pw * g.gx) then pw
      else (g.gx * g.gy - q * (pw * g.gx)) / g.gx) = min pw (g.gy - q * pw) := by
    rw [Nat.mul_comm g.gx g.gy]; exact stride_eq_min hpw hgx hq
  let s := min pw (g.gy - q * pw)
  have hs : 0 < s := min_pos hpw (by omega)
  have hv_lt_s : r % s < s := Nat.mod_lt r hs
  have hv_lt_pw : r % s < pw := Nat.lt_of_lt_of_le hv_lt_s (Nat.min_le_left _ _)
  have hfwd : rasterization2DRow pw g b =
      ⟨if q % 2 == 1 then g.gx - 1 - r / s else r / s, r % s + q * pw, b.bz⟩ := by
    unfold rasterization2DRow; dsimp only; rw [hstr]
  rw [hfwd]
  unfold unswizzle2DRow
  dsimp only
  obtain ⟨hq_eq, hv_eq⟩ := mod_add_div_mul (q := q) hv_lt_pw
  rw [hq_eq, hv_eq, hstr]
  have hr : r < s * g.gx := panelOffset_lt_stride_mul hpw hgx hk
  have hu : r / s < g.gx := by
    rw [Nat.div_lt_iff_lt_mul hs, Nat.mul_comm]; exact hr
  rw [serpentine_invol hu, div_mul_add_mod_eq, div_mul_add_mod_eq]
  obtain ⟨hby_eq, hbx_eq⟩ := mod_add_div_mul (q := b.by_) hbx
  cases b
  simp only [BlockIdx.mk.injEq]
  exact ⟨hbx_eq, hby_eq, trivial⟩

theorem rasterization2DRow_unswizzle2DRow {pw : Nat} {g : GridDim} {b : BlockIdx}
    (hpw : 0 < pw) (hg : g.NonEmpty) (hb : g.InBounds b) :
    rasterization2DRow pw g (unswizzle2DRow pw g b) = b := by
  obtain ⟨hgx, hgy, hgz⟩ := hg
  obtain ⟨hbx, hby, hbz⟩ := hb
  let q := b.by_ / pw
  let v := b.by_ % pw
  have hq : q * pw < g.gy := by
    have h1 : q * pw ≤ b.by_ := by rw [Nat.mul_comm]; exact Nat.mul_div_le b.by_ pw
    omega
  have hstr : (if q + 1 < ceilDiv (g.gx * g.gy) (pw * g.gx) then pw
      else (g.gx * g.gy - q * (pw * g.gx)) / g.gx) = min pw (g.gy - q * pw) := by
    rw [Nat.mul_comm g.gx g.gy]; exact stride_eq_min hpw hgx hq
  let s := min pw (g.gy - q * pw)
  have hv_lt : v < s := by
    have h1 : v < pw := Nat.mod_lt b.by_ hpw
    have h2 : q * pw + v = b.by_ := div_mul_add_mod_eq
    omega
  let u := if q % 2 == 1 then g.gx - 1 - b.bx else b.bx
  have hu : u < g.gx := serpentine_lt hbx
  have hpo_lt_ps : u * s + v < pw * g.gx := by
    have h1 : (u + 1) * s ≤ g.gx * s := Nat.mul_le_mul_right s hu
    rw [Nat.add_mul, Nat.one_mul] at h1
    have h2 : g.gx * s ≤ g.gx * pw := Nat.mul_le_mul_left g.gx (Nat.min_le_left _ _)
    rw [Nat.mul_comm g.gx pw] at h2
    omega
  let blockIdx := q * (pw * g.gx) + (u * s + v)
  have hinv : unswizzle2DRow pw g b = ⟨blockIdx % g.gx, blockIdx / g.gx, b.bz⟩ := by
    unfold unswizzle2DRow; dsimp only; rw [hstr]
  rw [hinv]
  unfold rasterization2DRow
  dsimp only
  have hlin : blockIdx % g.gx + blockIdx / g.gx * g.gx = blockIdx := by
    rw [Nat.add_comm, div_mul_add_mod_eq]
  rw [hlin]
  obtain ⟨hq_eq, hpo_eq⟩ := mul_comm_add_div_mod (q := q) hpo_lt_ps
  rw [hq_eq, hpo_eq, hstr]
  obtain ⟨hu_eq, hv_eq⟩ := mul_add_div_mod (u := u) hv_lt
  rw [hu_eq, hv_eq]
  have hcol : (if q % 2 == 1 then g.gx - 1 - u else u) = b.bx := serpentine_invol hbx
  have hrow : v + q * pw = b.by_ := by rw [Nat.add_comm]; exact div_mul_add_mod_eq
  cases b
  simp only [BlockIdx.mk.injEq]
  exact ⟨hcol, hrow, trivial⟩

/-! ### Bijection theorems for `rasterization2DColumn` -/

theorem rasterization2DColumn_inBounds {pw : Nat} {g : GridDim} {b : BlockIdx}
    (hpw : 0 < pw) (hg : g.NonEmpty) (hb : g.InBounds b) :
    g.InBounds (rasterization2DColumn pw g b) := by
  obtain ⟨hgx, hgy, hgz⟩ := hg
  obtain ⟨hbx, hby, hbz⟩ := hb
  unfold rasterization2DColumn
  dsimp only
  let k := b.bx + b.by_ * g.gx
  have hk : k < g.gx * g.gy := linear_lt hbx hby
  let q := k / (pw * g.gy)
  let r := k % (pw * g.gy)
  have hq : q * pw < g.gx := panel_mul_lt_of_div hk
  have hstr : (if q + 1 < ceilDiv (g.gx * g.gy) (pw * g.gy) then pw
      else (g.gx * g.gy - q * (pw * g.gy)) / g.gy) = min pw (g.gx - q * pw) :=
    stride_eq_min hpw hgy hq
  change g.InBounds ⟨r % _ + q * pw, if q % 2 == 1 then g.gy - 1 - r / _ else r / _, b.bz⟩
  rw [hstr]
  let s := min pw (g.gx - q * pw)
  have hs : 0 < s := min_pos hpw (by omega)
  have hr : r < s * g.gy := panelOffset_lt_stride_mul hpw hgy hk
  have hu : r / s < g.gy := by
    rw [Nat.div_lt_iff_lt_mul hs, Nat.mul_comm]; exact hr
  have hv : r % s < s := Nat.mod_lt r hs
  have hle : s ≤ g.gx - q * pw := Nat.min_le_right _ _
  refine ⟨?_, serpentine_lt hu, hbz⟩
  change r % s + q * pw < g.gx
  omega

theorem unswizzle2DColumn_inBounds {pw : Nat} {g : GridDim} {b : BlockIdx}
    (hpw : 0 < pw) (hg : g.NonEmpty) (hb : g.InBounds b) :
    g.InBounds (unswizzle2DColumn pw g b) := by
  obtain ⟨hgx, hgy, hgz⟩ := hg
  obtain ⟨hbx, hby, hbz⟩ := hb
  unfold unswizzle2DColumn
  dsimp only
  let q := b.bx / pw
  let v := b.bx % pw
  have hq : q * pw < g.gx := by
    have h1 : q * pw ≤ b.bx := by rw [Nat.mul_comm]; exact Nat.mul_div_le b.bx pw
    omega
  have hstr : (if q + 1 < ceilDiv (g.gx * g.gy) (pw * g.gy) then pw
      else (g.gx * g.gy - q * (pw * g.gy)) / g.gy) = min pw (g.gx - q * pw) :=
    stride_eq_min hpw hgy hq
  change g.InBounds ⟨(q * (pw * g.gy) + ((if q % 2 == 1 then g.gy - 1 - b.by_ else b.by_) * _ + v)) % g.gx,
    (q * (pw * g.gy) + ((if q % 2 == 1 then g.gy - 1 - b.by_ else b.by_) * _ + v)) / g.gx, b.bz⟩
  rw [hstr]
  let s := min pw (g.gx - q * pw)
  have hv_lt : v < s := by
    have h1 : v < pw := Nat.mod_lt b.bx hpw
    have h2 : q * pw + v = b.bx := div_mul_add_mod_eq
    omega
  let u := if q % 2 == 1 then g.gy - 1 - b.by_ else b.by_
  have hu : u < g.gy := serpentine_lt hby
  have hpo : u * s + v < s * g.gy := by
    have h1 : (u + 1) * s ≤ g.gy * s := Nat.mul_le_mul_right s hu
    rw [Nat.add_mul, Nat.one_mul] at h1
    rw [Nat.mul_comm s g.gy]
    omega
  have hbi : q * (pw * g.gy) + (u * s + v) < g.gy * g.gx := by
    have hs_le : q * pw + s ≤ g.gx := by omega
    have h1 : (q * pw + s) * g.gy ≤ g.gx * g.gy := Nat.mul_le_mul_right g.gy hs_le
    rw [Nat.add_mul, Nat.mul_assoc] at h1
    rw [Nat.mul_comm g.gy g.gx]
    omega
  refine ⟨Nat.mod_lt _ hgx, ?_, hbz⟩
  rw [Nat.div_lt_iff_lt_mul hgx]
  exact hbi

theorem unswizzle2DColumn_rasterization2DColumn {pw : Nat} {g : GridDim} {b : BlockIdx}
    (hpw : 0 < pw) (hg : g.NonEmpty) (hb : g.InBounds b) :
    unswizzle2DColumn pw g (rasterization2DColumn pw g b) = b := by
  obtain ⟨hgx, hgy, hgz⟩ := hg
  obtain ⟨hbx, hby, hbz⟩ := hb
  let k := b.bx + b.by_ * g.gx
  have hk : k < g.gx * g.gy := linear_lt hbx hby
  let q := k / (pw * g.gy)
  let r := k % (pw * g.gy)
  have hq : q * pw < g.gx := panel_mul_lt_of_div hk
  have hstr : (if q + 1 < ceilDiv (g.gx * g.gy) (pw * g.gy) then pw
      else (g.gx * g.gy - q * (pw * g.gy)) / g.gy) = min pw (g.gx - q * pw) :=
    stride_eq_min hpw hgy hq
  let s := min pw (g.gx - q * pw)
  have hs : 0 < s := min_pos hpw (by omega)
  have hv_lt_s : r % s < s := Nat.mod_lt r hs
  have hv_lt_pw : r % s < pw := Nat.lt_of_lt_of_le hv_lt_s (Nat.min_le_left _ _)
  have hfwd : rasterization2DColumn pw g b =
      ⟨r % s + q * pw, if q % 2 == 1 then g.gy - 1 - r / s else r / s, b.bz⟩ := by
    unfold rasterization2DColumn; dsimp only; rw [hstr]
  rw [hfwd]
  unfold unswizzle2DColumn
  dsimp only
  obtain ⟨hq_eq, hv_eq⟩ := mod_add_div_mul (q := q) hv_lt_pw
  rw [hq_eq, hv_eq, hstr]
  have hr : r < s * g.gy := panelOffset_lt_stride_mul hpw hgy hk
  have hu : r / s < g.gy := by
    rw [Nat.div_lt_iff_lt_mul hs, Nat.mul_comm]; exact hr
  rw [serpentine_invol hu, div_mul_add_mod_eq, div_mul_add_mod_eq]
  obtain ⟨hby_eq, hbx_eq⟩ := mod_add_div_mul (q := b.by_) hbx
  cases b
  simp only [BlockIdx.mk.injEq]
  exact ⟨hbx_eq, hby_eq, trivial⟩

theorem rasterization2DColumn_unswizzle2DColumn {pw : Nat} {g : GridDim} {b : BlockIdx}
    (hpw : 0 < pw) (hg : g.NonEmpty) (hb : g.InBounds b) :
    rasterization2DColumn pw g (unswizzle2DColumn pw g b) = b := by
  obtain ⟨hgx, hgy, hgz⟩ := hg
  obtain ⟨hbx, hby, hbz⟩ := hb
  let q := b.bx / pw
  let v := b.bx % pw
  have hq : q * pw < g.gx := by
    have h1 : q * pw ≤ b.bx := by rw [Nat.mul_comm]; exact Nat.mul_div_le b.bx pw
    omega
  have hstr : (if q + 1 < ceilDiv (g.gx * g.gy) (pw * g.gy) then pw
      else (g.gx * g.gy - q * (pw * g.gy)) / g.gy) = min pw (g.gx - q * pw) :=
    stride_eq_min hpw hgy hq
  let s := min pw (g.gx - q * pw)
  have hv_lt : v < s := by
    have h1 : v < pw := Nat.mod_lt b.bx hpw
    have h2 : q * pw + v = b.bx := div_mul_add_mod_eq
    omega
  let u := if q % 2 == 1 then g.gy - 1 - b.by_ else b.by_
  have hu : u < g.gy := serpentine_lt hby
  have hpo_lt_ps : u * s + v < pw * g.gy := by
    have h1 : (u + 1) * s ≤ g.gy * s := Nat.mul_le_mul_right s hu
    rw [Nat.add_mul, Nat.one_mul] at h1
    have h2 : g.gy * s ≤ g.gy * pw := Nat.mul_le_mul_left g.gy (Nat.min_le_left _ _)
    rw [Nat.mul_comm g.gy pw] at h2
    omega
  let blockIdx := q * (pw * g.gy) + (u * s + v)
  have hinv : unswizzle2DColumn pw g b = ⟨blockIdx % g.gx, blockIdx / g.gx, b.bz⟩ := by
    unfold unswizzle2DColumn; dsimp only; rw [hstr]
  rw [hinv]
  unfold rasterization2DColumn
  dsimp only
  have hlin : blockIdx % g.gx + blockIdx / g.gx * g.gx = blockIdx := by
    rw [Nat.add_comm, div_mul_add_mod_eq]
  rw [hlin]
  obtain ⟨hq_eq, hpo_eq⟩ := mul_comm_add_div_mod (q := q) hpo_lt_ps
  rw [hq_eq, hpo_eq, hstr]
  obtain ⟨hu_eq, hv_eq⟩ := mul_add_div_mod (u := u) hv_lt
  rw [hu_eq, hv_eq]
  have hrow : (if q % 2 == 1 then g.gy - 1 - u else u) = b.by_ := serpentine_invol hby
  have hcol : v + q * pw = b.bx := by rw [Nat.add_comm]; exact div_mul_add_mod_eq
  cases b
  simp only [BlockIdx.mk.injEq]
  exact ⟨hcol, hrow, trivial⟩

/-! ### Unified bijection theorems for `swizzleBlock` -/

theorem swizzleBlock_inBounds {cfg : SwizzleConfig} {g : GridDim} {b : BlockIdx}
    (hg : g.NonEmpty) (hcfg : cfg.Valid) (hb : g.InBounds b) :
    g.InBounds (swizzleBlock cfg g b) := by
  unfold swizzleBlock
  cases he : cfg.enable
  · simpa using hb
  · have hpw : 0 < cfg.panelSize := by
      rcases hcfg with h | h
      · simp [he] at h
      · exact h
    cases cfg.order
    · exact rasterization2DRow_inBounds hpw hg hb
    · exact rasterization2DColumn_inBounds hpw hg hb

theorem unswizzleBlock_inBounds {cfg : SwizzleConfig} {g : GridDim} {b : BlockIdx}
    (hg : g.NonEmpty) (hcfg : cfg.Valid) (hb : g.InBounds b) :
    g.InBounds (unswizzleBlock cfg g b) := by
  unfold unswizzleBlock
  cases he : cfg.enable
  · simpa using hb
  · have hpw : 0 < cfg.panelSize := by
      rcases hcfg with h | h
      · simp [he] at h
      · exact h
    cases cfg.order
    · exact unswizzle2DRow_inBounds hpw hg hb
    · exact unswizzle2DColumn_inBounds hpw hg hb

theorem unswizzleBlock_swizzleBlock {cfg : SwizzleConfig} {g : GridDim} {b : BlockIdx}
    (hg : g.NonEmpty) (hcfg : cfg.Valid) (hb : g.InBounds b) :
    unswizzleBlock cfg g (swizzleBlock cfg g b) = b := by
  unfold swizzleBlock unswizzleBlock
  cases he : cfg.enable
  · rfl
  · have hpw : 0 < cfg.panelSize := by
      rcases hcfg with h | h
      · simp [he] at h
      · exact h
    cases cfg.order
    · exact unswizzle2DRow_rasterization2DRow hpw hg hb
    · exact unswizzle2DColumn_rasterization2DColumn hpw hg hb

theorem swizzleBlock_unswizzleBlock {cfg : SwizzleConfig} {g : GridDim} {b : BlockIdx}
    (hg : g.NonEmpty) (hcfg : cfg.Valid) (hb : g.InBounds b) :
    swizzleBlock cfg g (unswizzleBlock cfg g b) = b := by
  unfold swizzleBlock unswizzleBlock
  cases he : cfg.enable
  · rfl
  · have hpw : 0 < cfg.panelSize := by
      rcases hcfg with h | h
      · simp [he] at h
      · exact h
    cases cfg.order
    · exact rasterization2DRow_unswizzle2DRow hpw hg hb
    · exact rasterization2DColumn_unswizzle2DColumn hpw hg hb

/-! ### Grid block schedules and permutation theorem -/

private theorem nodup_map_of_inj_on {α β : Type} {f : α → β} :
    ∀ {l : List α}, l.Nodup → (∀ a ∈ l, ∀ b ∈ l, f a = f b → a = b) → (l.map f).Nodup
  | [], _, _ => List.nodup_nil
  | a :: t, hnd, hinj => by
    rw [List.map_cons, List.nodup_cons]
    obtain ⟨ha, ht⟩ := List.nodup_cons.mp hnd
    refine ⟨?_, nodup_map_of_inj_on ht (fun x hx y hy =>
      hinj x (List.mem_cons_of_mem a hx) y (List.mem_cons_of_mem a hy))⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨x, hxt, hfx⟩
    have := hinj x (List.mem_cons_of_mem a hxt) a List.mem_cons_self hfx
    exact ha (this ▸ hxt)

private theorem nodup_flatMap_of {α β : Type} {f : α → List β} :
    ∀ {l : List α}, l.Nodup → (∀ a ∈ l, (f a).Nodup) →
      (∀ a ∈ l, ∀ b ∈ l, a ≠ b → ∀ x, x ∈ f a → x ∉ f b) → (l.flatMap f).Nodup
  | [], _, _, _ => List.nodup_nil
  | a :: t, hnd, hfa, hdisj => by
    obtain ⟨ha, ht⟩ := List.nodup_cons.mp hnd
    rw [List.flatMap_cons, List.nodup_append]
    refine ⟨hfa a List.mem_cons_self,
      nodup_flatMap_of ht (fun b hb => hfa b (List.mem_cons_of_mem a hb))
        (fun x hx y hy => hdisj x (List.mem_cons_of_mem a hx) y (List.mem_cons_of_mem a hy)),
      ?_⟩
    intro x hxa y hyt hxy
    subst hxy
    rcases List.mem_flatMap.mp hyt with ⟨b, hbt, hxb⟩
    have hne : a ≠ b := fun e => ha (e ▸ hbt)
    exact hdisj a List.mem_cons_self b (List.mem_cons_of_mem a hbt) hne x hxa hxb

private theorem perm_of_nodup_iff {α : Type} :
    ∀ {l₁ l₂ : List α}, l₁.Nodup → l₂.Nodup → (∀ x, x ∈ l₁ ↔ x ∈ l₂) → l₁.Perm l₂
  | [], l₂, _, _, h => by
    cases l₂ with
    | nil => exact .nil
    | cons a _ => exact absurd ((h a).mpr List.mem_cons_self) (by simp)
  | a :: t, l₂, hnd₁, hnd₂, h => by
    have ha : a ∈ l₂ := (h a).mp List.mem_cons_self
    obtain ⟨p, q, rfl⟩ := List.append_of_mem ha
    have hpq : (a :: (p ++ q)).Perm (p ++ a :: q) := List.perm_middle.symm
    have hnd_apq : (a :: (p ++ q)).Nodup := hpq.nodup_iff.mpr hnd₂
    obtain ⟨ha_not_pq, hnd_pq⟩ := List.nodup_cons.mp hnd_apq
    obtain ⟨ha_not_t, hnd_t⟩ := List.nodup_cons.mp hnd₁
    have hiff : ∀ x, x ∈ t ↔ x ∈ p ++ q := fun x => by
      have hx := h x
      rw [List.mem_cons, List.mem_append, List.mem_cons] at hx
      rw [List.mem_append]
      constructor
      · intro hxt
        have hne : x ≠ a := fun e => ha_not_t (e ▸ hxt)
        rcases hx.mp (Or.inr hxt) with hxp | rfl | hxq
        · exact Or.inl hxp
        · exact absurd rfl hne
        · exact Or.inr hxq
      · intro hxpq
        have hne : x ≠ a := fun e => ha_not_pq (e ▸ List.mem_append.mpr hxpq)
        have h2 : x ∈ p ∨ x = a ∨ x ∈ q := hxpq.imp id Or.inr
        rcases hx.mpr h2 with rfl | hxt
        · exact absurd rfl hne
        · exact hxt
    exact ((perm_of_nodup_iff hnd_t hnd_pq hiff).cons a).trans hpq

/-- Canonical physical grid order (`bz` outermost, `by_` middle, `bx` innermost, matching
CUDA linearization `bx + by * gx + bz * gx * gy`). -/
def gridBlocks (g : GridDim) : List BlockIdx :=
  (List.range g.gz).flatMap fun bz =>
    (List.range g.gy).flatMap fun by_ =>
      (List.range g.gx).map fun bx =>
        ⟨bx, by_, bz⟩

/-- Logical block schedule induced by `T.use_swizzle`: physical blocks mapped through
`swizzleBlock`. -/
def swizzledBlocks (cfg : SwizzleConfig) (g : GridDim) : List BlockIdx :=
  (gridBlocks g).map (swizzleBlock cfg g)

theorem mem_gridBlocks {g : GridDim} {b : BlockIdx} :
    b ∈ gridBlocks g ↔ g.InBounds b := by
  unfold gridBlocks GridDim.InBounds
  simp only [List.mem_flatMap, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨bz, hbz, by_, hby, bx, hbx, rfl⟩
    exact ⟨hbx, hby, hbz⟩
  · rintro ⟨hbx, hby, hbz⟩
    exact ⟨b.bz, hbz, b.by_, hby, b.bx, hbx, rfl⟩

theorem gridBlocks_nodup (g : GridDim) : (gridBlocks g).Nodup := by
  unfold gridBlocks
  refine nodup_flatMap_of List.nodup_range (fun bz _ => ?_) ?_
  · refine nodup_flatMap_of List.nodup_range (fun by_ _ => ?_) ?_
    · exact nodup_map_of_inj_on List.nodup_range (fun _ _ _ _ h => (BlockIdx.mk.inj h).1)
    · intro a _ b _ hab x hxa hxb
      rcases List.mem_map.mp hxa with ⟨_, _, rfl⟩
      rcases List.mem_map.mp hxb with ⟨_, _, h⟩
      exact hab (BlockIdx.mk.inj h).2.1.symm
  · intro a _ b _ hab x hxa hxb
    simp only [List.mem_flatMap, List.mem_map] at hxa hxb
    rcases hxa with ⟨_, _, _, _, rfl⟩
    rcases hxb with ⟨_, _, _, _, h⟩
    exact hab (BlockIdx.mk.inj h).2.2.symm

theorem swizzledBlocks_disabled {cfg : SwizzleConfig} (h : cfg.enable = false) (g : GridDim) :
    swizzledBlocks cfg g = gridBlocks g := by
  unfold swizzledBlocks
  have hfn : swizzleBlock cfg g = id := funext (swizzleBlock_disabled h g)
  rw [hfn, List.map_id]

theorem swizzledBlocks_perm {cfg : SwizzleConfig} {g : GridDim}
    (hg : g.NonEmpty) (hcfg : cfg.Valid) :
    (swizzledBlocks cfg g).Perm (gridBlocks g) := by
  have hnd_g : (gridBlocks g).Nodup := gridBlocks_nodup g
  have hnd_s : (swizzledBlocks cfg g).Nodup := by
    unfold swizzledBlocks
    refine nodup_map_of_inj_on hnd_g ?_
    intro b₁ hb₁ b₂ hb₂ heq
    have h1 := mem_gridBlocks.mp hb₁
    have h2 := mem_gridBlocks.mp hb₂
    have hinv := congrArg (unswizzleBlock cfg g) heq
    rw [unswizzleBlock_swizzleBlock hg hcfg h1, unswizzleBlock_swizzleBlock hg hcfg h2] at hinv
    exact hinv
  refine perm_of_nodup_iff hnd_s hnd_g ?_
  intro b
  unfold swizzledBlocks
  rw [List.mem_map]
  constructor
  · rintro ⟨a, ha, rfl⟩
    exact mem_gridBlocks.mpr (swizzleBlock_inBounds hg hcfg (mem_gridBlocks.mp ha))
  · intro hb
    have hbi := mem_gridBlocks.mp hb
    exact ⟨unswizzleBlock cfg g b,
      mem_gridBlocks.mpr (unswizzleBlock_inBounds hg hcfg hbi),
      swizzleBlock_unswizzleBlock hg hcfg hbi⟩

/-! ### Grid-level semantics, block independence, and call-list erasure -/

/-- Execute a grid by running `runBlock` over `blocks` in list order from state `s`. -/
def runGrid {σ : Type} (runBlock : BlockIdx → σ → σ) (blocks : List BlockIdx) (s : σ) : σ :=
  Erase.runSteps runBlock blocks s

/-- Every pair of in-bounds threadblocks commutes under `runBlock`. -/
def BlockIndependent {σ : Type} (runBlock : BlockIdx → σ → σ) (g : GridDim) : Prop :=
  ∀ b₁ b₂, g.InBounds b₁ → g.InBounds b₂ → Erase.Commutes runBlock b₁ b₂

/-- When `enable = false`, `T.use_swizzle` is a no-op unconditionally (no independence needed). -/
theorem runGrid_swizzled_of_disabled {σ : Type} (runBlock : BlockIdx → σ → σ)
    {cfg : SwizzleConfig} (h : cfg.enable = false) (g : GridDim) (s : σ) :
    runGrid runBlock (swizzledBlocks cfg g) s = runGrid runBlock (gridBlocks g) s := by
  rw [swizzledBlocks_disabled h]

/-- General grid-level swizzle erasure: when every pair of blocks whose relative order is
inverted by `swizzleBlock` commutes, the swizzled grid produces the same state as the
canonical physical grid. -/
theorem runGrid_swizzled_eq_of_commutes {σ : Type} (runBlock : BlockIdx → σ → σ)
    {cfg : SwizzleConfig} {g : GridDim} (hg : g.NonEmpty) (hcfg : cfg.Valid)
    (hcomm : ∀ b₁ b₂,
      [b₁, b₂].Sublist (swizzledBlocks cfg g) →
      [b₂, b₁].Sublist (gridBlocks g) →
      Erase.Commutes runBlock b₁ b₂) (s : σ) :
    runGrid runBlock (swizzledBlocks cfg g) s = runGrid runBlock (gridBlocks g) s :=
  Erase.runSteps_eq_of_perm runBlock (swizzledBlocks_perm hg hcfg) hcomm s

/-- Under `BlockIndependent`, erasing `T.use_swizzle` preserves the exact grid result. -/
theorem runGrid_swizzled_eq {σ : Type} (runBlock : BlockIdx → σ → σ)
    {cfg : SwizzleConfig} {g : GridDim} (hg : g.NonEmpty) (hcfg : cfg.Valid)
    (hind : BlockIndependent runBlock g) (s : σ) :
    runGrid runBlock (swizzledBlocks cfg g) s = runGrid runBlock (gridBlocks g) s := by
  refine runGrid_swizzled_eq_of_commutes runBlock hg hcfg ?_ s
  intro b₁ b₂ _ hsub
  have hb₂ : b₂ ∈ gridBlocks g := hsub.subset List.mem_cons_self
  have hb₁ : b₁ ∈ gridBlocks g := hsub.subset (List.mem_cons_of_mem _ List.mem_cons_self)
  exact hind b₁ b₂ (mem_gridBlocks.mp hb₁) (mem_gridBlocks.mp hb₂)

/-! ### Disjoint-footprint helper for discharging `BlockIndependent` -/

/-- Read/write cell footprints of a per-block transition on a cell map `α → β`. -/
structure BlockFootprint {α β : Type} (runBlock : BlockIdx → (α → β) → (α → β)) where
  reads : BlockIdx → α → Prop
  writes : BlockIdx → α → Prop
  frame : ∀ b s a, ¬ writes b a → runBlock b s a = s a
  reads_determine : ∀ b s₁ s₂, (∀ a, reads b a → s₁ a = s₂ a) →
    ∀ a, writes b a → runBlock b s₁ a = runBlock b s₂ a

/-- Distinct in-bounds blocks have non-conflicting read/write footprints: neither writes a
cell that the other reads or writes. -/
def DisjointFootprints {α β : Type} {runBlock : BlockIdx → (α → β) → (α → β)}
    (fp : BlockFootprint runBlock) (g : GridDim) : Prop :=
  ∀ b₁ b₂, g.InBounds b₁ → g.InBounds b₂ → b₁ ≠ b₂ →
    ∀ a, fp.writes b₁ a → ¬ fp.reads b₂ a ∧ ¬ fp.writes b₂ a

/-- Non-conflicting block footprints imply `BlockIndependent`. -/
theorem blockIndependent_of_disjointFootprints {α β : Type}
    {runBlock : BlockIdx → (α → β) → (α → β)}
    (fp : BlockFootprint runBlock) {g : GridDim} (hdisj : DisjointFootprints fp g) :
    BlockIndependent runBlock g := by
  intro b₁ b₂ hb₁ hb₂ s
  by_cases heq : b₁ = b₂
  · subst heq; rfl
  · funext a
    by_cases hw₁ : fp.writes b₁ a
    · have hnw₂ : ¬ fp.writes b₂ a := (hdisj b₁ b₂ hb₁ hb₂ heq a hw₁).2
      rw [fp.frame b₂ _ a hnw₂]
      exact fp.reads_determine b₁ (runBlock b₂ s) s
        (fun x hx => fp.frame b₂ s x fun hwx => (hdisj b₂ b₁ hb₂ hb₁ (Ne.symm heq) x hwx).1 hx)
        a hw₁
    · by_cases hw₂ : fp.writes b₂ a
      · rw [fp.frame b₁ _ a hw₁]
        exact (fp.reads_determine b₂ (runBlock b₁ s) s
          (fun x hx => fp.frame b₁ s x fun hwx => (hdisj b₁ b₂ hb₁ hb₂ heq x hwx).1 hx)
          a hw₂).symm
      · rw [fp.frame b₁ _ a hw₁, fp.frame b₂ _ a hw₂, fp.frame b₂ _ a hw₂, fp.frame b₁ _ a hw₁]

/-- Disjoint block footprints directly justify erasing `T.use_swizzle`. -/
theorem runGrid_swizzled_eq_of_disjointFootprints {α β : Type}
    {runBlock : BlockIdx → (α → β) → (α → β)}
    (fp : BlockFootprint runBlock) {cfg : SwizzleConfig} {g : GridDim}
    (hg : g.NonEmpty) (hcfg : cfg.Valid) (hdisj : DisjointFootprints fp g) (s : α → β) :
    runGrid runBlock (swizzledBlocks cfg g) s = runGrid runBlock (gridBlocks g) s :=
  runGrid_swizzled_eq runBlock hg hcfg (blockIndependent_of_disjointFootprints fp hdisj) s

/-! ### Contract call-list erasure for `T.use_swizzle` -/

/-- Drop `T.use_swizzle` calls from a contract call list (parallel to `Erase.eraseAnnotateLayout`). -/
def eraseUseSwizzle (calls : List TileOpCall) : List TileOpCall :=
  calls.filter (·.contract != `T.use_swizzle)

/-- Within a single block, dropping `T.use_swizzle` calls whose per-block meaning is a skip
preserves the block's result. -/
theorem eraseUseSwizzle_runSteps {σ : Type} (run : TileOpCall → σ → σ)
    (skip : ∀ c : TileOpCall, c.contract = `T.use_swizzle → run c = id)
    (calls : List TileOpCall) (s : σ) :
    Erase.runSteps run (eraseUseSwizzle calls) s = Erase.runSteps run calls s :=
  Erase.runSteps_filter_of_skip run _ (fun c hc => skip c (by simpa using hc)) calls s

private theorem runGrid_congr {σ : Type} {f g : BlockIdx → σ → σ}
    (h : ∀ b s, f b s = g b s) :
    ∀ (blocks : List BlockIdx) (s : σ), runGrid f blocks s = runGrid g blocks s
  | [], _ => rfl
  | b :: bs, s => by
    simp only [runGrid, Erase.runSteps_cons, h b s]
    exact runGrid_congr h bs (g b s)

/-- Grid-level erasure of a disabled `T.use_swizzle` call: both the call and its schedule
effect drop unconditionally. -/
theorem eraseUseSwizzle_runGrid_of_disabled {σ : Type}
    (runCall : BlockIdx → TileOpCall → σ → σ)
    (skip : ∀ b (c : TileOpCall), c.contract = `T.use_swizzle → runCall b c = id)
    {cfg : SwizzleConfig} (hdis : cfg.enable = false)
    (g : GridDim) (calls : List TileOpCall) (s : σ) :
    runGrid (fun b => Erase.runSteps (runCall b) calls) (swizzledBlocks cfg g) s =
      runGrid (fun b => Erase.runSteps (runCall b) (eraseUseSwizzle calls)) (gridBlocks g) s := by
  rw [runGrid_swizzled_of_disabled _ hdis]
  exact runGrid_congr (fun b s' => (eraseUseSwizzle_runSteps (runCall b) (skip b) calls s').symm)
    (gridBlocks g) s

/-- Grid-level erasure of `T.use_swizzle` under `BlockIndependent`: running the swizzled grid
with `calls` produces the same state as running the canonical physical grid with
`eraseUseSwizzle calls`. -/
theorem eraseUseSwizzle_runGrid {σ : Type}
    (runCall : BlockIdx → TileOpCall → σ → σ)
    (skip : ∀ b (c : TileOpCall), c.contract = `T.use_swizzle → runCall b c = id)
    {cfg : SwizzleConfig} {g : GridDim} (hg : g.NonEmpty) (hcfg : cfg.Valid)
    (calls : List TileOpCall)
    (hind : BlockIndependent (fun b => Erase.runSteps (runCall b) (eraseUseSwizzle calls)) g)
    (s : σ) :
    runGrid (fun b => Erase.runSteps (runCall b) calls) (swizzledBlocks cfg g) s =
      runGrid (fun b => Erase.runSteps (runCall b) (eraseUseSwizzle calls)) (gridBlocks g) s := by
  have hcongr :
      runGrid (fun b => Erase.runSteps (runCall b) calls) (swizzledBlocks cfg g) s =
        runGrid (fun b => Erase.runSteps (runCall b) (eraseUseSwizzle calls))
          (swizzledBlocks cfg g) s :=
    runGrid_congr (fun b s' => (eraseUseSwizzle_runSteps (runCall b) (skip b) calls s').symm)
      (swizzledBlocks cfg g) s
  rw [hcongr]
  exact runGrid_swizzled_eq _ hg hcfg hind s

/-- Grid-level erasure for a `SwizzleConfig` decoded directly from a `T.use_swizzle` contract
call via `SwizzleConfig.ofCall?`. -/
theorem eraseUseSwizzle_runGrid_ofCall {σ : Type}
    (runCall : BlockIdx → TileOpCall → σ → σ)
    (skip : ∀ b (c : TileOpCall), c.contract = `T.use_swizzle → runCall b c = id)
    {c : TileOpCall} {cfg : SwizzleConfig} (hdec : SwizzleConfig.ofCall? c = some cfg)
    {g : GridDim} (hg : g.NonEmpty) (calls : List TileOpCall)
    (hind : BlockIndependent (fun b => Erase.runSteps (runCall b) (eraseUseSwizzle calls)) g)
    (s : σ) :
    runGrid (fun b => Erase.runSteps (runCall b) calls) (swizzledBlocks cfg g) s =
      runGrid (fun b => Erase.runSteps (runCall b) (eraseUseSwizzle calls)) (gridBlocks g) s :=
  eraseUseSwizzle_runGrid runCall skip hg (SwizzleConfig.ofCall?_valid hdec) calls hind s

end VeriTile.TileLang.UseSwizzle
