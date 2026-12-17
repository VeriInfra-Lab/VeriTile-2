import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveReady
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWorkerSweep

/-! #1472. Active output cells carry BF16 copies of the original
input. A masked or ill-typed source can be uninitialized, so only the
slotted receive buffer is claimed to preserve the exact source cell. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}

open Grid
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue
variable {init : DistState} {cs : Schedule} {f : Config PC}


structure Output (p : Params) (m z : DistState) : Prop where
  compact : AllToAllV p.compactLayout (tensor (H := p.H) m "input_tensor") (tensor z "output")
  slotted : AllToAllV p.slottedLayout (tensor (H := p.H) m "input_tensor") (tensor z "recv_buf")
  copied : ∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
    z.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val)) =
      CopyGrid.copied (m.cell (regAddr s "input_tensor" ((p.sendOffset s d + i) * p.H + j.val)))
  slot : ∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
    z.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val)) =
      m.cell (regAddr s "input_tensor" ((p.sendOffset s d + i) * p.H + j.val))
  frame : ∀ d : Fin p.W, ∀ off ≥ p.totalRecv d * p.H,
    z.cell (outAddr d off) = m.cell (outAddr d off)

theorem worker_output {xs : List (Fin p.W × Fin p.W)} {m z : DistState}
    (ready : Ready p sms w (Staging.ready p m) f) (all : ∀ pair, pair ∈ xs)
    (same : ∀ q, (∀ pair ∈ xs, q ∉ writes p pair.1 pair.2) → z.cell q = f.mem.cell q)
    (out : ∀ pair ∈ xs, ∀ i j, i < p.count pair.2 pair.1 → j < p.H →
        z.cell (outAddr pair.1 (cell p.H (p.recvOffset pair.1 pair.2) i j)) =
          CopyGrid.copied (f.mem.cell (recvAddr pair.1 (cell p.H (pair.2.val * p.M) i j)))) :
    Output p m z := by
  have source (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :
      f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val)) =
        m.cell (regAddr s "input_tensor" ((p.sendOffset s d + i) * p.H + j.val)) := by
    rw [ready.slot s d i hi j]
    apply Staging.staged p _ m s (List.mem_finRange s)
    apply lt_of_lt_of_le _ (Nat.mul_le_mul_right _
      (show p.sendOffset s d + i + 1 ≤ p.totalSend s by
        have := p.sendOffset_add_le_totalSend s d
        omega))
    rw [Nat.succ_mul]
    omega
  have copied (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :=
    (out (d,s) (all _) i j.val hi j.isLt).trans (congrArg CopyGrid.copied (source s d i hi j))
  have slot (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :=
    (same _ (show ∀ pair ∈ xs, recvAddr d ((s.val * p.M + i) * p.H + j.val) ∉
      writes p pair.1 pair.2 from by simp [writes,recvAddr,outAddr])).trans (source s d i hi j)
  refine ⟨?_,?_,copied,slot,?_⟩
  · intro s d i hi j
    exact (congrArg (fun x : MemCell => (x.readAs .bf16).join.getD 0)
      (copied s d i hi j)).trans (CopyGrid.copied_read _)
  · intro s d i hi j
    exact congrArg (fun x : MemCell => (x.readAs .bf16).join.getD 0) (slot s d i hi j)
  · intro d off end_le
    have outside (r s : Fin p.W) (i : Nat) (hi : i < p.count s r) (j : Nat) (hj : j < p.H) :
        outAddr d off ≠ outAddr r ((p.recvOffset r s + i) * p.H + j) := by
      intro eq
      have dr : d = r := by simpa [outAddr, Fin.ext_iff] using congrArg Addr.space eq
      subst r
      exact compact_outside hi hj end_le (congrArg Addr.offset eq)
    rw [same _ (by rintro ⟨r,s⟩ _ ⟨i,j,hi,hj,eq⟩; exact outside r s i hi j hj eq)]
    rw [ready.frame _ (by simp [outAddr,Params.recvCell,recvAddr]) outside
      (by simp [outAddr,midMarker])]
    apply Staging.frame
    rintro r _ ⟨k,_,eq⟩
    have := congrArg Addr.region eq
    simp [outAddr,sendAddr] at this


#axiomsClean worker_output
/--
info: Trust assumptions used by worker_output:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_output

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
