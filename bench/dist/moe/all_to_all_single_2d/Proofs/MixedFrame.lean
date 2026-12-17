import bench.dist.moe.all_to_all_single_2d.Proofs.MixedState

/-! #1472. The erased events can change only private staging
counters. Ordinary stores on both sides keep the data frame. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

variable {m n u v : DistState} {W : Nat} {x y : Machine}

theorem Same.put (same : Same m n) (w : CellWrites) (q : Addr) (val : MemCell) :
    Same (w.put m q val) (w.put n q val) := by
  intro r hr hs
  by_cases h : r = q
  · subst r
    rw [w.read_same,w.read_same]
  · rw [w.read_other _ _ _ _ h,w.read_other _ _ _ _ h,same r hr hs]

theorem Source.stable (ok : Source p m n) (a : Stable u m) (b : Stable v n) :
    Source p u v :=
  fun r off h => (a _ (.inr (.inl rfl))).trans ((ok r off h).trans (b _ (.inl rfl)).symm)

theorem Position.stable {l : Launch PC} {a : Agent} {i j : Option (Cursor PC)}
    (ok : Position p l m n a i j) (left : Stable u m) (right : Stable v n) :
    Position p l u v a i j := by
  rcases ok with ⟨nc,eq,ready⟩ | early | ⟨r,eq,none,localPC⟩
  · exact .inl ⟨nc,eq,fun _ _ e h => (ready _ _ e h).stable left right⟩
  · exact .inr (.inl early)
  · refine .inr (.inr ⟨r,eq,none,?_⟩)
    have marker : Flag u r 0 ↔ Flag m r 0 := by
      unfold Flag
      rw [left _ (.inr (.inr rfl))]
    rcases localPC with ⟨pc,h⟩ | ⟨pc,h,data⟩ | ⟨pc,live⟩
    · exact .inl ⟨pc,marker.mpr h⟩
    · exact .inr (.inl ⟨pc,marker.mpr h,fun off bound =>
        (left _ (.inl rfl)).trans ((data off bound).trans (right _ (.inl rfl)).symm)⟩)
    · exact .inr (.inr ⟨pc,live.stable left right⟩)

theorem Log.counter (m : Log W x.history y.history) (initial : Counter → Nat) (c : Counter)
    (ok : ∀ q, c = .word q → q.region ≠ "D1.stage.stream") :
    Counter.value initial x.trace c = Counter.value initial y.trace c := by
  unfold Counter.value Machine.trace
  generalize x.history = left, y.history = right at *
  induction m with
  | nil => rfl
  | keep m a ih => simp only [List.filterMap_append,List.foldl_append,ih]
  | deliver m a t i j ih =>
    simp only [List.filterMap_append,List.foldl_append,ih]; rfl
  | stage m e ev _ ih =>
    rw [List.filterMap_append,List.foldl_append,ih]
    rcases ev with h | ⟨a,r,h|h⟩
    · simp [h]
    · have diff : Counter.word (book r).word ≠ c := fun eq => ok _ eq.symm rfl
      simp [h,CurrentStreamOrder.Bookkeeping.release,Event.bump?,diff]
    · simp [h,CurrentStreamOrder.Bookkeeping.acquire,Event.bump?]

theorem Log.flight (m : Log W x.history y.history) (q : Addr) :
    InFlight x.trace q ↔ InFlight y.trace q := by
  have eq (t : Transfer) : t.pending x.trace = t.pending y.trace := by
    have same (e : Event) (ne : ∀ r, (book r).acquire ≠ e ∧ (book r).release ≠ e) :
        x.trace.countP (fun x => x.2 = e) = y.trace.countP (fun x => x.2 = e) := by
      unfold Machine.trace
      generalize x.history = left, y.history = right at *
      induction m with
      | nil => rfl
      | keep m a ih => simp only [List.filterMap_append,List.countP_append,ih]
      | deliver m a t i j ih =>
        simp only [List.filterMap_append,List.countP_append,ih]; rfl
      | stage m a ev _ ih =>
        rw [List.filterMap_append,List.countP_append,ih]
        rcases ev with h | ⟨b,r,h|h⟩
        · simp [h]
        · simp [h,(ne r).2]
        · simp [h,(ne r).1]
    unfold Transfer.pending
    rw [same (.initiate t) (by simp [CurrentStreamOrder.Bookkeeping.acquire,CurrentStreamOrder.Bookkeeping.release]),
      same (.complete t) (by simp [CurrentStreamOrder.Bookkeeping.acquire,CurrentStreamOrder.Bookkeeping.release])]
  simp only [InFlight,eq]


#axiomsClean Same.put
/--
info: Trust assumptions used by Same.put:
  none
-/
#guard_msgs in
#print_trust_assumptions Same.put

#axiomsClean Source.stable
/--
info: Trust assumptions used by Source.stable:
  none
-/
#guard_msgs in
#print_trust_assumptions Source.stable

#axiomsClean Position.stable
/--
info: Trust assumptions used by Position.stable:
  none
-/
#guard_msgs in
#print_trust_assumptions Position.stable

#axiomsClean Log.counter
/--
info: Trust assumptions used by Log.counter:
  none
-/
#guard_msgs in
#print_trust_assumptions Log.counter

#axiomsClean Log.flight
/--
info: Trust assumptions used by Log.flight:
  none
-/
#guard_msgs in
#print_trust_assumptions Log.flight

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
