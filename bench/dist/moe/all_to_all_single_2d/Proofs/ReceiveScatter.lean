import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFold

/-! #1472. Memory effect of one masked receive tile, including the
BF16 load and store conversions. The unselected value is arbitrary. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

abbrev Index (rows cols : Nat) := TileIndex [rows,cols]

def live {rows cols : Nat} (H n k : Nat) (ij : Index rows cols) : Prop :=
  ij.2.1.val < H ∧ k * rows + ij.1.val < n

instance {rows cols : Nat} (H n k : Nat) (ij : Index rows cols) :
    Decidable (live H n k ij) := by unfold live; infer_instance

def addr {rows cols : Nat} (H base k : Nat) (ij : Index rows cols) :=
  (base + k * rows + ij.1.val) * H + ij.2.1.val

def cell (H base i j : Nat) := (base + i) * H + j

/-- The copied rectangle is a range of rows of one column of the
split matrix. All other regions and offsets are framed. -/
structure Copies (H src dst lo hi : Nat) (before after : BlockState) : Prop where
  hit : ∀ i j, lo ≤ i → i < hi → j < H →
    after.mem "output" (cell H dst i j) = CopyGrid.copied (before.mem "recv_buf" (cell H src i j))
  frame : ∀ (r : RegionName) o, (∀ i j, lo ≤ i → i < hi → j < H →
    ¬ (r = "output" ∧ o = cell H dst i j)) → after.mem r o = before.mem r o

variable {rows cols H n src dst k : Nat}

def writeAt (H n dst k : Nat) (v : Tile .bf16 [rows,cols]) (st : BlockState)
    (ij : Index rows cols) :=
  if live H n k ij then st.writeMemTyped .bf16 "output" (addr H dst k ij) (v.data ij)
  else st

def Reads (H n src k : Nat) (st : BlockState) (v : Tile .bf16 [rows,cols]) : Prop :=
  ∀ ij : Index rows cols, live H n k ij →
    v.data ij = st.readMemValue .bf16 "recv_buf" (addr H src k ij)

private theorem miss (v : Tile .bf16 [rows,cols]) (r : RegionName) (o : Nat)
    (xs : List (Index rows cols)) (b : BlockState)
    (h : ∀ ij ∈ xs, live H n k ij → ¬ (r = "output" ∧ o = addr H dst k ij)) :
    (xs.foldl (writeAt H n dst k v) b).mem r o = b.mem r o := by
  induction xs generalizing b with
  | nil => rfl
  | cons a xs ih =>
    rw [List.foldl_cons,ih _ (fun i mem => h i (List.mem_cons_of_mem _ mem))]
    by_cases ha : live H n k a
    · simp [writeAt,ha,BlockState.writeMemTyped,BlockState.writeMemAs,h a (by simp) ha]
    · simp [writeAt,ha]

private theorem hit (v : Tile .bf16 [rows,cols]) (st : BlockState) (read : Reads H n src k st v)
    (xs : List (Index rows cols)) (b : BlockState) (i j : Nat)
    (h : ∃ ij ∈ xs, live H n k ij ∧ cell H dst i j = addr H dst k ij) :
    (xs.foldl (writeAt H n dst k v) b).mem "output" (cell H dst i j) =
      CopyGrid.copied (st.mem "recv_buf" (cell H src i j)) := by
  induction xs generalizing b with
  | nil => simp at h
  | cons a xs ih =>
    rw [List.foldl_cons]
    by_cases later : ∃ ij ∈ xs, live H n k ij ∧ cell H dst i j = addr H dst k ij
    · exact ih _ later
    rw [miss v _ _ xs _ (by
      intro ij mem active eq
      exact later ⟨ij,mem,active,eq.2⟩)]
    obtain ⟨ij,mem,active,eq⟩ := h
    rcases List.mem_cons.mp mem with same | rest
    · subst ij
      have srcEq : cell H src i j = addr H src k a := by
        simp only [cell,addr,Nat.add_mul] at eq ⊢
        omega
      unfold writeAt
      rw [if_pos active,read a active,srcEq]
      simp only [BlockState.writeMemTyped,BlockState.writeMemAs,eq,and_self,ite_true]
      simp only [BlockState.readMemValue,BlockState.readMemAs,CopyGrid.copied,FloatDType.toTileDType]
      cases (st.mem "recv_buf" (addr H src k a)).readAs .bf16 <;> rfl
    exact (later ⟨ij,rest,active,eq⟩).elim

theorem scatter (v : Tile .bf16 [rows,cols]) (st b : BlockState)
    (wide : H ≤ cols) (read : Reads H n src k st v) (mem : b.mem = st.mem) :
    let f := (TileShape.allIndices [rows,cols]).foldl (writeAt H n dst k v) b
    f.regs = b.regs ∧ Copies H src dst (k * rows) (min n ((k+1)*rows)) st f := by
  refine ⟨?_,?_,?_⟩
  · generalize TileShape.allIndices [rows,cols] = xs
    clear mem
    induction xs generalizing b with
    | nil => rfl
    | cons a xs ih =>
      rw [List.foldl_cons,ih]
      unfold writeAt
      split <;> rfl
  · intro i j lo hi hj
    have lt : i - k*rows < rows := by rw [Nat.add_mul] at hi; omega
    let idx : Index rows cols := (⟨_,lt⟩,⟨j,by omega⟩,PUnit.unit)
    apply hit v st read _ b
    refine ⟨idx,TileShape.mem_allIndices _ _,⟨hj,?_⟩,?_⟩
    · change k*rows + (i-k*rows) < n
      omega
    · unfold cell addr
      congr 2
      change dst + i = dst + k*rows + (i-k*rows)
      omega
  · intro r o outside
    rw [miss v _ _ _ _ (by
      intro ij _ active
      have lt := ij.1.isLt
      have hi : k*rows + ij.1.val < min n ((k+1)*rows) := by
        rw [Nat.add_mul]
        have := active.2
        omega
      simpa only [cell,addr,Nat.add_assoc] using
        outside (k*rows + ij.1.val) ij.2.1.val (by omega) hi active.1),mem]

#axiomsClean miss
/--
info: Trust assumptions used by miss:
  none
-/
#guard_msgs in
#print_trust_assumptions miss

#axiomsClean hit
/--
info: Trust assumptions used by hit:
  none
-/
#guard_msgs in
#print_trust_assumptions hit

#axiomsClean scatter
/--
info: Trust assumptions used by scatter:
  none
-/
#guard_msgs in
#print_trust_assumptions scatter

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
