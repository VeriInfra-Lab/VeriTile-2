import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveSerial
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShape

/-! #1472. Replay compiled unpacking from a slotted snapshot in
independent orders per rank. This is a sequential refinement of the
aggregate result, with the BF16 semantics of the compiled copy. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

variable {p : Params} {rows cols : Nat}

def Permutations (p : Params) (order : Fin p.W → List (Fin p.W)) : Prop :=
  ∀ d, (order d).Perm (List.finRange p.W)

def Unpacked (p : Params) (rows cols : Nat) (m : DistState)
    (send : RankTensor p.W (Nat × Fin p.H)) : Prop :=
  ∀ order, Permutations p order → ∀ old : Fin p.W → Buffer,
    ∃ out : Fin p.W → Buffer,
      (∀ d, grid p d rows cols (order d) (fun n => m.cell (recvAddr d n)) (old d) = some (out d)) ∧
      AllToAllV p.compactLayout send
        (fun d pos => ((out d (pos.1 * p.H + pos.2.val)).readAs .bf16).join.getD 0) ∧
      ∀ d : Fin p.W, ∀ k ≥ p.totalRecv d * p.H, out d k = old d k

/-- All active output cells agree with the abstract copy after the
compiled BF16 conversion. No type or finiteness is needed on input cells. -/
theorem agrees (d : Fin p.W) (safe : ∀ s, Shape p d s rows cols)
    (order : List (Fin p.W)) (perm : order.Perm (List.finRange p.W))
    (m : DistState) (s : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :
    let k := cell p.H (p.recvOffset d s) i j.val
    (grid p d rows cols order (fun n => m.cell (recvAddr d n))
      (fun n => m.cell (outAddr d n))).map (fun out => out k) =
      ((p.copyAllSeg d "output").run m).map (fun f => CopyGrid.copied (f.cell (outAddr d k))) := by
  intro k
  obtain ⟨out,run,h⟩ := serial safe order (fun n => m.cell (recvAddr d n))
    (fun n => m.cell (outAddr d n))
  have mem : s ∈ order := perm.mem_iff.mpr (by simp)
  dsimp only [Params.copyAllSeg,Option.map_some,k]
  rw [run, Option.map_some, h.read s mem i j.val hi j.isLt]
  exact congrArg (fun v => some (CopyGrid.copied v))
    (p.copyAllState_cell_hit (safe s).width d plainRegion_output m s i hi j j.isLt).symm

theorem compact (safe : ∀ d s, Shape p d s rows cols) (m : DistState)
    (send : RankTensor p.W (Nat × Fin p.H))
    (slots : AllToAllV p.slottedLayout send (tensor m "recv_buf")) :
    Unpacked p rows cols m send := by
  intro order perm old
  choose out run res using fun d =>
    serial (safe d) (order d) (fun n => m.cell (recvAddr d n)) (old d)
  refine ⟨out,run,?_,?_⟩
  · intro s d i hi j
    dsimp only [Params.compactLayout]
    have mem : s ∈ order d := (perm d).mem_iff.mpr (by simp)
    have eq := (res d).read s mem i j.val hi j.isLt
    unfold cell at eq
    rw [eq, CopyGrid.copied_read]
    exact slots s d i hi j
  · intro d k hk
    apply (res d).frame
    rintro s _ ⟨i,j,hi,hj,eq⟩
    exact compact_outside hi hj hk eq

#axiomsClean agrees
/--
info: Trust assumptions used by agrees:
  none
-/
#guard_msgs in
#print_trust_assumptions agrees

#axiomsClean compact
/--
info: Trust assumptions used by compact:
  none
-/
#guard_msgs in
#print_trust_assumptions compact

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
