-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:143-180,572-606
-- Licence: MIT
-- Changes: transcribed to Lean; model the default BF16 host indices and prove their relation to the signed S7 layouts.
import VeriTile.Dist.Spec.AllToAll
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
namespace VeriTile.Bench.T04.HostLayout
open VeriTile.Dist

/-- Exclusive prefix over the source's expert counts or sender lengths. -/
def before (length : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k+1 => before length k + length k

private theorem before_mono (f : Nat → Nat) : Monotone (before f) := by
  intro a b h
  induction b, h using Nat.le_induction with
  | base => exact le_rfl
  | succ n _ ih => exact ih.trans (Nat.le_add_right _ _)

/-- Row numbers selected by the BF16 host slice and concatenation at T04:582–600. -/
def selected (M : Nat) (length : Nat → Nat) : Nat → List Nat
  | 0 => []
  | k+1 => selected M length k ++ (List.range (length k)).map (fun i => k*M+i)

private theorem selected_length (M : Nat) (f : Nat → Nat) (n : Nat) :
    (selected M f n).length = before f n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [selected,before,ih]

/-- Every occupied compact row comes from the corresponding padded sender slot. -/
theorem selected_get (M n s i : Nat) (f : Nat → Nat) (hs : s < n) (hi : i < f s) :
    (selected M f n)[before f s+i]? = some (s*M+i) := by
  induction n with
  | zero => omega
  | succ k ih =>
    rw [selected]
    by_cases e : s=k
    · subst k
      rw [List.getElem?_append_right (by rw [selected_length]; omega),selected_length,
        Nat.add_sub_cancel_left,List.getElem?_map,List.getElem?_range hi]
      rfl
    · have lt : s < k := by omega
      have bound := before_mono f (show s+1 ≤ k by omega)
      change before f s + f s ≤ before f k at bound
      rw [List.getElem?_append_left (by rw [selected_length]; omega)]
      exact ih lt

def rows (experts : Nat) (count : Nat → Nat → Nat) (s d : Nat) : Nat :=
  before (count s) ((d+1)*experts) - before (count s) (d*experts)

/-- Dispatch source offsets are expert prefixes. Receive offsets are prefixes
of the rows that each sender contributed at the destination. -/
def compact (n experts : Nat) (count : Nat → Nat → Nat) : AllToAllLayout n where
  count s d := rows experts count s d
  sendOffset s d := before (count s) (d*experts)
  recvOffset d s := before (fun q => rows experts count q d) s

def slotted (n experts M : Nat) (count : Nat → Nat → Nat) : AllToAllLayout n :=
  { compact n experts count with recvOffset := fun _ s => s.val*M }

/-- Read the BF16 host view after T04 selects a buffer bank and concatenates
the occupied prefixes of fixed-size sender slots. Uncovered rows read zero. -/
def packed {n : Nat} {ι : Type} (experts M : Nat) (count : Nat → Nat → Nat)
    (bank : Nat) (physical : RankTensor n (Nat × ι)) : RankTensor n (Nat × ι) :=
  fun d r => match (selected M (fun q => rows experts count q d) n)[r.1]? with
    | some offset => physical d (bank*n*M + offset, r.2)
    | none => 0

theorem dispatch_iff {n : Nat} {ι : Type} (experts M bank : Nat) (count : Nat → Nat → Nat)
    (send physical : RankTensor n (Nat × ι)) :
    AllToAllV (compact n experts count) send (packed experts M count bank physical) ↔
      AllToAllV (slotted n experts M count) send
        (fun d r => physical d (bank*n*M+r.1,r.2)) := by
  constructor <;> intro h s d i hi j
  · have v := h s d i hi j
    unfold packed at v
    change (match (selected M _ n)[before (fun q => rows experts count q d) s+i]? with
      | some off => physical d (bank*n*M+off,j) | none => 0) = _ at v
    rw [selected_get M n s i _ s.isLt hi] at v
    exact v
  · unfold packed
    change (match (selected M _ n)[before (fun q => rows experts count q d) s+i]? with
      | some off => physical d (bank*n*M+off,j) | none => 0) = _
    rw [selected_get M n s i _ s.isLt hi]
    exact h s d i hi j

private theorem before_add (f : Nat → Nat) (a b : Nat) :
    before f (a+b) = before f a + before (fun i => f (a+i)) b := by
  induction b with
  | zero => simp [before]
  | succ b ih => simp [before,ih,Nat.add_assoc]

private theorem before_congr {f g : Nat → Nat} (n : Nat) (h : ∀ i < n, f i = g i) :
    before f n = before g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [before,before,ih (fun i hi => h i (by omega)),h n (by omega)]

theorem rows_from_fields (e : Nat) (count : Nat → Nat → Nat) (s d : Nat) :
    rows e count s d = before (fun i => count s (d*e+i)) e := by
  simp [rows,Nat.succ_mul,before_add]

theorem capacity (n e M : Nat) (count : Nat → Nat → Nat)
    (enough : ∀ s d : Fin n, rows e count s d ≤ M) : (slotted n e M count).WellFormed :=
  AllToAllLayout.slotted_wellFormed _ M (fun _ _ => rfl) enough

theorem compact_wellFormed (n e : Nat) (count : Nat → Nat → Nat) :
    (compact n e count).WellFormed := by
  apply AllToAllLayout.prefix_wellFormed _ (fun d i => before (fun q => rows e count q d) i)
  · intro d i j h; exact before_mono _ h
  · intros; rfl
  · intro s d; change rows e count s d ≤ (before _ s.val + _) - before _ s.val; simp

/-- Global word of the count or trailing return offset in the actual int32
split receive buffer, including the selected host bank. T04:155–166,572–587. -/
def headerWord (n e bank sender field : Nat) := bank*(n*e+n)+sender*(e+1)+field

/-- The host sums just the expert columns of each header, and concatenates those
prefixes of the fixed-size slots. The trailer has a distinct role in combine. -/
def hostPacked {n : Nat} {ι : Type} (e M bank : Nat) (header : Nat → Nat → Nat)
    (physical : RankTensor n (Nat × ι)) : RankTensor n (Nat × ι) :=
  fun d r => match (selected M (fun s => before (fun j => header d (headerWord n e bank s j)) e) n)[r.1]? with
    | some offset => physical d (bank*n*M+offset,r.2)
    | none => 0

private theorem selected_congr (M k : Nat) (f g : Nat → Nat) (h : ∀ i < k, f i = g i) :
    selected M f k = selected M g k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [selected,selected,ih (fun i hi => h i (by omega)),h k (by omega)]

theorem host_packed_eq {n : Nat} {ι : Type} (e M bank : Nat) (header count : Nat → Nat → Nat)
    (physical : RankTensor n (Nat × ι))
    (fields : ∀ d s : Fin n, ∀ j < e, header d (headerWord n e bank s j) = count s (d*e+j)) :
    hostPacked e M bank header physical = packed e M count bank physical := by
  funext d r
  unfold hostPacked packed
  have eq := selected_congr M n (fun s => before (fun j => header d (headerWord n e bank s j)) e)
    (fun s => rows e count s d) (by
      intro s hs
      dsimp only
      rw [rows_from_fields]
      exact before_congr e (fun j hj => fields d ⟨s,hs⟩ j hj))
  rw [eq]

/-- Host reshape, discard trailing offsets, and flatten prior to cumsum. -/
def flatCounts (n e bank : Nat) (header : Nat → Nat → Nat) (dest word : Nat) :=
  header dest (headerWord n e bank (word/e) (word%e))

private theorem flat_boundary (n e bank : Nat) (e_pos : 0 < e) (header : Nat → Nat → Nat)
    (count : Nat → Nat → Nat) (d k : Nat) (hk : k ≤ n)
    (h : ∀ s < n, ∀ j < e, header d (headerWord n e bank s j) = count s (d*e+j)) :
    before (flatCounts n e bank header d) (k*e) = before (fun q => rows e count q d) k := by
  induction k with
  | zero => simp [before]
  | succ k ih =>
    rw [Nat.succ_mul,before_add,ih (by omega),before,rows_from_fields]
    congr 1
    apply before_congr
    intro j hj
    unfold flatCounts
    rw [Nat.mul_comm k e,Nat.mul_add_div e_pos,Nat.div_eq_of_lt hj,Nat.add_zero,
        Nat.mul_add_mod,Nat.mod_eq_of_lt hj]
    exact h k (by omega) j hj

/-- Layout computed by the host: the counting row is transposed by groups of
experts. The final int32 header word, separated before flattening, supplies
the original sender's return row. -/
def combine (n e bank : Nat) (header : Nat → Nat → Nat) : AllToAllLayout n where
  count d s := rows e (flatCounts n e bank header) d s
  sendOffset d s := before (flatCounts n e bank header d) (s*e)
  recvOffset s d := header d (headerWord n e bank s e)

theorem combine_eq_transpose (n e bank : Nat) (e_pos : 0 < e) (count header : Nat → Nat → Nat)
    (fields : ∀ d s : Fin n, ∀ j < e, header d (headerWord n e bank s j) = count s (d*e+j))
    (trailer : ∀ d s : Fin n, header d (headerWord n e bank s e) = before (count s) (d*e)) :
    combine n e bank header = (compact n e count).transpose := by
  have hb (d : Fin n) (k : Nat) (hk : k ≤ n) :=
    flat_boundary n e bank e_pos header count d k hk (fun s hs j hj => fields d ⟨s,hs⟩ j hj)
  unfold combine compact AllToAllLayout.transpose
  congr 1
  · funext d s
    change before _ ((s.val+1)*e) - before _ (s.val*e) = rows e count s d
    rw [hb d (s.val+1) s.isLt,hb d s (Nat.le_of_lt s.isLt),before,Nat.add_sub_cancel_left]
  · funext d s; exact hb d s (Nat.le_of_lt s.isLt)
  · funext s d; exact trailer d s

/-- The two physical phases return each occupied row to its sender's original expert-sorted position. -/
theorem round_trip {n : Nat} {ι : Type} (e M bank : Nat) (e_pos : 0 < e)
    (count header : Nat → Nat → Nat) (send physical back : RankTensor n (Nat × ι))
    (fields : ∀ d s : Fin n, ∀ j < e, header d (headerWord n e bank s j) = count s (d*e+j))
    (trailer : ∀ d s : Fin n, header d (headerWord n e bank s e) = before (count s) (d*e))
    (forward : AllToAllV (slotted n e M count) send (fun d r => physical d (bank*n*M+r.1,r.2)))
    (returned : AllToAllV (combine n e bank header) (hostPacked e M bank header physical) back)
    (s d : Fin n) (i : Nat) (hi : i < rows e count s d) (j : ι) :
    back s (before (count s) (d*e)+i,j) = send s (before (count s) (d*e)+i,j) := by
  rw [combine_eq_transpose _ _ _ e_pos count header fields trailer,
      host_packed_eq e M bank header count physical fields] at returned
  exact allToAllV_roundTrip ((dispatch_iff _ _ _ count send physical).mpr forward) returned s d i hi j

#axiomsClean round_trip

#axiomsClean host_packed_eq
#axiomsClean combine_eq_transpose

#axiomsClean capacity
#axiomsClean compact_wellFormed
#axiomsClean selected_get
#axiomsClean dispatch_iff
#print_trust_assumptions round_trip
end VeriTile.Bench.T04.HostLayout
