import bench.equiv.gemm_split_k.Kernels
import VeriTile.Equiv.Grid

/-! Per-output projection of all legal grid orders. Both executors below use
the same lemma. No arithmetic law is used in the projection. -/
namespace VeriTile.Bench.GemmSplitK
open Triton Equiv
noncomputable section

def grid (size parts : Nat) : Grid := ⟨[size,parts]⟩
abbrev Ix (size parts : Nat) := GridIndex (grid size parts)
abbrev Mem (C : Type) := RegionName → Nat → C

variable {size parts : Nat}

def index (j : Fin size) (p : Fin parts) : Ix size parts :=
  fun ax => ⟨if ax.val = 0 then j.val else p.val, by
    have h := ax.isLt
    change ax.val < 2 at h
    rcases (show ax.val = 0 ∨ ax.val = 1 by omega) with e | e <;>
      simp [grid, Grid.dim, e]⟩

theorem byCoords (i : Ix size parts) (j : Fin size) (p : Fin parts) :
    i = index j p ↔ i.toPids 0 = j.val ∧ i.toPids 1 = p.val := by
  constructor
  · rintro rfl
    exact ⟨rfl,rfl⟩
  · rintro ⟨x,y⟩
    funext ax
    apply Fin.ext
    have h := ax.isLt
    change ax.val < 2 at h
    rcases (show ax = ⟨0,show 0 < 2 by decide⟩ ∨ ax = ⟨1,show 1 < 2 by decide⟩ by
      rcases (show ax.val = 0 ∨ ax.val = 1 by omega) with e | e
      · exact .inl (Fin.ext e)
      · exact .inr (Fin.ext e)) with rfl | rfl
    · exact x
    · exact y

/-- Pull just the visits to output j out of an arbitrary legal order. -/
def visits (j : Nat) (xs : List (Ix size parts)) :=
  xs.filter fun i => decide (i.toPids 0 = j)

theorem oneVisit (j : Fin size) (xs : List (Ix size 1)) (once : xs.Nodup)
    (all : ∀ i, i ∈ xs) : visits j.val xs = [index j 0] := by
  have h : (visits j.val xs).Perm [index j 0] := by
    apply (List.perm_ext_iff_of_nodup (once.filter _) (by simp)).2
    intro i
    have hi : i.toPids 1 < 1 := (i ⟨1,show 1 < 2 by decide⟩).isLt
    simp [all, byCoords,show i.toPids 1 = 0 by omega]
  simpa using h

theorem twoVisits (j : Fin size) (xs : List (Ix size 2)) (once : xs.Nodup)
    (all : ∀ i, i ∈ xs) :
    visits j.val xs = [index j 0,index j 1] ∨ visits j.val xs = [index j 1,index j 0] := by
  have h : (visits j.val xs).Perm [index j 0,index j 1] := by
    have ne : index j (0 : Fin 2) ≠ index j (1 : Fin 2) := fun eq =>
      absurd ((byCoords ..).mp eq).2 (show (0 : Nat) ≠ 1 by decide)
    apply (List.perm_ext_iff_of_nodup (once.filter _) (by simp [ne])).2
    intro i
    have hi : i.toPids 1 < 2 := (i ⟨1,show 1 < 2 by decide⟩).isLt
    simp [all, byCoords]
    omega
  generalize visits j.val xs = v at *
  have hl := h.length_eq
  match v with
  | [a,b] =>
    obtain ⟨ha,hb⟩ : (a = index j 0 ∨ a = index j 1) ∧ (b = index j 0 ∨ b = index j 1) :=
      ⟨by simpa using h.mem_iff.mp (by simp : a ∈ [a,b]),
       by simpa using h.mem_iff.mp (by simp : b ∈ [a,b])⟩
    have cover : index j 0 ∈ [a,b] ∧ index j 1 ∈ [a,b] :=
      ⟨h.mem_iff.mpr (by simp), h.mem_iff.mpr (by simp)⟩
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> simp_all
  | [] | [_] | _::_::_::_ => simp at hl

structure Ops (C V : Type) where
  read : C → V
  pack : V → C
  cancel : ∀ x, read (pack x) = x
  add : V → V → V
  mul : V → V → V

namespace Ops
variable {C V : Type} (d : Ops C V)

def lane (m : Mem C) (N j k : Nat) : V :=
  d.mul (d.read (m "A" (j / N * 4 + k))) (d.read (m "B" (j % N + k * N)))

def update (m : Mem C) (N j parts p : Nat) (v : V) : V :=
  let x := d.lane m N j
  if parts = 1 then
    d.add (d.add (d.add (d.add v (x 0)) (x 1)) (x 2)) (x 3)
  else d.add v (d.add (x (p * 2)) (x (p * 2 + 1)))

def effect (m : Mem C) (N j parts p : Nat) : Mem C :=
  fun r o => if r = "C" ∧ o = j then
    d.pack (d.update m N j parts p (d.read (m "C" j))) else m r o

/-- All programs execute, and only visits to j contribute to its value.
The induction allows interleavings with arbitrary other output addresses. -/
theorem fold {S : Type} (mem : S → Mem C) (job : S → Ix size parts → Option S)
    (N : Nat) (step : ∀ s i, ∃ f, job s i = some f ∧
      mem f = d.effect (mem s) N (i.toPids 0) parts (i.toPids 1))
    (xs : List (Ix size parts)) (s : S) :
    ∃ f, xs.foldlM job s = some f ∧ ∀ j,
      d.read (mem f "C" j) = (visits j xs).foldl
        (fun acc i => d.update (mem s) N j parts (i.toPids 1) acc)
        (d.read (mem s "C" j)) := by
  induction xs generalizing s with
  | nil => exact ⟨s,rfl,fun _ => rfl⟩
  | cons i xs ih =>
    obtain ⟨t,ht,mt⟩ := step s i
    obtain ⟨f,hf,mf⟩ := ih t
    refine ⟨f,by simp [ht,hf],fun j => ?_⟩
    rw [mf,mt]
    have same : d.update (d.effect (mem s) N (i.toPids 0) parts (i.toPids 1)) N j =
        d.update (mem s) N j := by
      funext a b c
      simp [update,lane,effect]
    rw [same]
    by_cases h : i.toPids 0 = j
    · simp [visits, h, effect, d.cancel]
    · simp [visits, h, Ne.symm h, effect]
end Ops

end
end VeriTile.Bench.GemmSplitK
