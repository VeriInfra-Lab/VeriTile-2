-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/p2p.py:66-85
-- Licence: MIT
-- Changes: transcribed to Lean; specialize a BF16 blocking get to two ranks
import VeriTile.Dist.Frontend.TritonExt.PointerCasts
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.P2P
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonExt.PointerCasts

def chunk (words grid : Nat) := (2 * words + grid - 1) / grid

def start (words grid pid : Nat) := pid * chunk words grid

def count (words grid pid : Nat) :=
  min (start words grid pid + chunk words grid) (2 * words) - start words grid pid

/-- The BF16 allocation, cast, and call operands go through the public pointer adapter. -/
def sourceGet (words grid pid : Nat) :=
  let binding : VeriTile.Dist.Frontend.TritonExt.PointerCasts.Launch := {
    pointers := [⟨"src_ptr", ⟨.global 0, "buf", 4096, 2 * words, .bf16, Bool.true⟩, .bf16⟩]
    integers := [("data_copy_begin", start words grid pid),
      ("data_copy_real_size", count words grid pid), ("src_pe", 1)] }
  with_pointer_views binding in triton {
    src_ptr = src_ptr.to(tl.pointer_type(tl.int8))
    libshmem_device.getmem_block(src_ptr + data_copy_begin, src_ptr + data_copy_begin,
        data_copy_real_size, src_pe)
  }

def intervalGet (words grid pid : Nat) : Access :=
  let atRank : Nat → CellRange := fun r => ⟨⟨.global r, "buf", start words grid pid / 2⟩, count words grid pid / 2⟩
  .get (atRank 0) (atRank 1)

/-- One positive, aligned BF16 launch. Require all CTA starts to be valid even on a
short tail, with the scalar arithmetic in range and the pointer projection checked. -/
structure Accepted (words grid : Nat) : Prop where
  positive : 0 < words
  live : 0 < grid
  fits : 2 * words + grid + chunk words grid < 2^31
  alignment : chunk words grid % 2 = 0
  valid : ∀ pid < grid, start words grid pid ≤ 2 * words
  checked : ∀ pid < grid, sourceGet words grid pid = .ok [intervalGet words grid pid]

def Covers (words grid pid i : Nat) : Prop :=
  start words grid pid / 2 ≤ i ∧
  i < start words grid pid / 2 + count words grid pid / 2

instance (words grid pid i : Nat) : Decidable (Covers words grid pid i) := by
  unfold Covers
  infer_instance

variable {words grid i pid : Nat}

theorem projection (a : Accepted words grid) (p : pid < grid) :
    start words grid pid % 2 = 0 ∧ count words grid pid % 2 = 0 ∧
    start words grid pid + count words grid pid ≤ 2 * words := by
  have h : start words grid pid % 2 = 0 := by simp [start, Nat.mul_mod, a.alignment]
  have := a.alignment
  have := a.valid pid p
  unfold count
  omega

theorem partition (a : Accepted words grid) (hi : i < words) :
    ∃! pid, pid < grid ∧ Covers words grid pid i := by
  have bound : 2 * words ≤ grid * chunk words grid := by
    have := Nat.mod_lt (2 * words + grid - 1) a.live
    have := Nat.mod_add_div (2 * words + grid - 1) grid
    unfold chunk
    omega
  have c : 0 < chunk words grid := by
    by_contra! eq
    rw [show chunk words grid = 0 by omega, Nat.mul_zero] at bound
    omega
  refine ⟨2 * i / chunk words grid, ?_, ?_⟩
  · have p : 2 * i / chunk words grid < grid := (Nat.div_lt_iff_lt_mul c).mpr (by omega)
    refine ⟨p, ?_⟩
    obtain ⟨h, _, _⟩ := projection a p
    have lower := Nat.div_mul_le_self (2 * i) (chunk words grid)
    have upper := (Nat.div_lt_iff_lt_mul c).mp (Nat.lt_succ_self (2 * i / chunk words grid))
    rw [Nat.succ_mul (2 * i / chunk words grid)] at upper
    have := a.alignment
    unfold Covers count start
    unfold start at h
    omega
  · rintro j ⟨p, h⟩
    have := (projection a p).1
    unfold Covers count start at h
    unfold start at this
    have u : 2 * i / chunk words grid < j + 1 :=
      (Nat.div_lt_iff_lt_mul c).mpr (by rw [Nat.add_mul j 1, Nat.one_mul]; omega)
    have l : j ≤ 2 * i / chunk words grid := (Nat.le_div_iff_mul_le c).mpr (by omega)
    omega

/-- Raw BF16 words. No arithmetic or format conversion is performed. -/
abbrev Buffer := Nat → BitVec 16

/-- Execute an adapter get from a stable sender at completion. Each buffer is
indexed in its own BF16 cells. Reject failed projections and wrong endpoints. -/
def applyGet (src stage : Buffer) (access : Except String (List Access)) : Option Buffer := do
  let .ok [.get dst remote] := access | none
  guard (dst.first.space = .global 0 ∧ remote.first.space = .global 1 ∧
    dst.first.region = "buf" ∧ remote.first.region = "buf" ∧ dst.cells = remote.cells)
  return fun i =>
    if dst.first.offset ≤ i ∧ i < dst.first.offset + dst.cells
    then src (i - dst.first.offset + remote.first.offset) else stage i

def completes (words grid : Nat) (src : Buffer) : List Nat → Buffer → Option Buffer
  | [], stage => some stage
  | pid :: rest, stage => do
      let next ← applyGet src stage (sourceGet words grid pid)
      completes words grid src rest next

private def delivered (words grid : Nat) (src : Buffer) (pid : Nat) (stage : Buffer) : Buffer :=
  fun i => if Covers words grid pid i then src i else stage i

theorem one_get (a : Accepted words grid) (p : pid < grid) (src stage : Buffer) :
    applyGet src stage (sourceGet words grid pid) =
      some (delivered words grid src pid stage) := by
  rw [a.checked pid p]
  simp [applyGet, intervalGet, guard]
  funext i
  unfold delivered Covers
  split_ifs with h
  · rw [Nat.sub_add_cancel h.1]
  · rfl

private theorem all_gets (a : Accepted words grid) (src : Buffer) (order : List Nat)
    (valid : ∀ pid ∈ order, pid < grid) (stage : Buffer) :
    completes words grid src order stage =
      some (order.foldl (fun s p => delivered words grid src p s) stage) := by
  induction order generalizing stage with
  | nil => rfl
  | cons j js ih =>
    rw [completes, one_get a (valid j (by simp))]
    exact ih (fun p hp => valid p (by simp [hp])) _

/-- The same-dtype copy into a distinct target reads exactly the requested prefix. -/
def hostCopy (words : Nat) (stage target : Buffer) : Buffer :=
  fun i => if i < words then stage i else target i

def receive (words grid : Nat) (order : List Nat) (src stage target : Buffer) :=
  (completes words grid src order stage).map (fun buf => hostCopy words buf target)

private theorem delivered_cell (src stage : Buffer) (order : List Nat)
    (hit : stage i = src i ∨ ∃ pid ∈ order, Covers words grid pid i) :
    (order.foldl (fun s p => delivered words grid src p s) stage) i = src i := by
  induction order generalizing stage with
  | nil => simpa using hit
  | cons j js ih =>
    apply ih
    by_cases h : Covers words grid j i
    · exact Or.inl (by simp [delivered, h])
    rcases hit with e | ⟨p, mem, cov⟩
    · exact Or.inl (by simp [delivered, h, e])
    rcases List.mem_cons.mp mem with e | mem
    · exact False.elim (h (e ▸ cov))
    · exact Or.inr ⟨p, mem, cov⟩

/-- For every order in which all CTAs have completed, the typed host copy returns
the sender's BF16 payload and leaves the rest of the target unchanged. -/
theorem copy_complete (a : Accepted words grid) (order : List Nat)
    (done : order.Perm (List.range grid)) (src stage target : Buffer) :
    receive words grid order src stage target = some (fun i => if i < words then src i else target i) := by
  unfold receive
  rw [all_gets a src order (fun p hp => List.mem_range.mp (done.mem_iff.mp hp)), Option.map_some]
  congr 1
  funext k
  by_cases h : k < words
  · obtain ⟨p, ⟨hp, cov⟩, _⟩ := partition a h
    simp only [hostCopy, if_pos h]
    exact delivered_cell src stage order (Or.inr ⟨p, done.mem_iff.mpr (List.mem_range.mpr hp), cov⟩)
  · simp [hostCopy, h]

theorem default_launch : Accepted (8192 * 6144) 8 := by
  constructor
  · decide
  · decide
  · decide
  · decide
  · intro p hp; interval_cases p <;> decide
  · intro p hp; interval_cases p <;> rfl

example : sourceGet (8192 * 6144) 7 0 =
    .error "pointer view: byte count is not divisible by the buffer unit" := rfl
example : sourceGet (8192 * 6144) 7 1 =
    .error "pointer view: transfer start is not cell aligned" := rfl

/-- Three CTAs consume two, two and one BF16 cells respectively. -/
theorem short_tail : Accepted 5 3 := by
  constructor
  · decide
  · decide
  · decide
  · decide
  · intro p hp; interval_cases p <;> decide
  · intro p hp; interval_cases p <;> rfl

example (src stage target : Buffer) : receive 1 2 [0, 1] src stage target = none := by rfl

theorem small_launch : Accepted 2 2 := by
  constructor
  · decide
  · decide
  · decide
  · decide
  · intro p hp; interval_cases p <;> decide
  · intro p hp; interval_cases p <;> rfl

private def payload : Buffer := fun i => if i = 0 then 0x4000 else 0x3f80

/-- Without waiting for CTA 1, copying the stage misses the second payload word. -/
theorem early_copy :
    (receive 2 2 [0] payload (fun _ => 0) (fun _ => 0xffff)).map (· 1) = some 0 ∧
    (receive 2 2 [0,1] payload (fun _ => 0) (fun _ => 0xffff)).map (· 1) = some 0x3f80 := by
  decide

#axiomsClean partition
#axiomsClean one_get
#axiomsClean copy_complete
#axiomsClean default_launch
#axiomsClean early_copy
#print_trust_assumptions copy_complete

end VeriTile.Bench.P2P
