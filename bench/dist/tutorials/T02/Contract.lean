import bench.dist.tutorials.T02.Kernels
import VeriTile.Dist.Exec
import VeriTile.Dist.Spec.AllGather

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton

def payload (rank offset : Nat) : Addr := ⟨.global rank, "payload", offset⟩
def flag (rank sender : Nat) : Addr := ⟨.global rank, "ready", sender⟩

def chunk (rank sender width : Nat) : List Addr :=
  (List.range width).map (fun i => payload rank (sender * width + i))

def transfer (sender peer width : Nat) : Transfer :=
  ⟨chunk sender sender width, chunk peer sender width, Bool.false,
   some ⟨.word (flag peer sender), .set, 1, .shmem .release⟩⟩

/-- The active CTA index for a remote destination in the repaired dispatch. -/
def ctaFor (n sender peer : Nat) : Nat :=
  if sender < peer then peer - sender - 1 else n - sender + peer - 1

theorem routes_to_each_peer (r d : Fin n) (remote : r ≠ d) :
    ctaFor n r d < n - 1 ∧ (r.val + ctaFor n r d + 1) % n = d.val := by
  have ne : r.val ≠ d.val := fun e => remote (Fin.ext e)
  have hr := r.isLt
  have hd := d.isLt
  unfold ctaFor
  split
  · rename_i less
    have route : r.val + (d.val-r.val-1) + 1 = d.val := by omega
    exact ⟨by omega, by rw [route, Nat.mod_eq_of_lt hd]⟩
  · rename_i back
    have route : r.val + (n-r.val+d.val-1) + 1 = d.val+n := by omega
    exact ⟨by omega, by rw [route, Nat.add_mod_right, Nat.mod_eq_of_lt hd]⟩

theorem active_peer_unique (r : Fin n) {p q : Nat} (hp : p < n - 1) (hq : q < n - 1)
    (same : (r.val+p+1)%n = (r.val+q+1)%n) : p = q := by
  have hr := r.isLt
  have bounded (k : Nat) (hk : k < n-1) :
      (r.val+k+1)%n = if r.val+k+1 < n then r.val+k+1 else r.val+k+1-n := by
    split
    · exact Nat.mod_eq_of_lt (by omega)
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
  rw [bounded p hp, bounded q hq] at same
  split at same <;> split at same <;> omega

theorem active_excludes_self (r : Fin n) (p : Nat) (active : p < n-1) :
    (r.val+p+1)%n ≠ r.val := by
  have hr := r.isLt
  by_cases h : r.val + p + 1 < n
  · rw [Nat.mod_eq_of_lt h]
    omega
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    omega

/-- The source's contiguous rank chunk is the first coordinate of S7's
allGather; the unit coordinate represents each flattened scalar element. -/
def Inputs (x : RankTensor n (Fin width × Unit)) (s : DistState) : Prop :=
  ∀ (r : Fin n) (i : Fin width), s.cell (payload r (r.val*width+i)) = .of .fp16 (x r (i, ()))

def Result (x : RankTensor n (Fin width × Unit)) (s : DistState) : Prop :=
  ∀ (dst src : Fin n) (i : Fin width),
    s.cell (payload dst (src.val*width+i)) = .of .fp16 (allGather x dst (finProdFinEquiv (src, i), ()))

theorem result_of_cells (x : RankTensor n (Fin width × Unit)) (s : DistState)
    (cells : ∀ (dst src : Fin n) (i : Fin width),
      s.cell (payload dst (src.val*width+i)) = .of .fp16 (x src (i, ()))) : Result x s := by
  intro dst src i
  rw [allGather_apply]
  exact cells dst src i

#axiomsClean routes_to_each_peer
#axiomsClean active_peer_unique
#axiomsClean active_excludes_self
#axiomsClean result_of_cells
end VeriTile.Bench.T02.RouteB
