import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFootprint
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWorkerStep

/-! D1 #1472. Run any list of distinct receiver CTAs. Every worker reads
the slots of the initial configuration and preserves the output cells of
all other workers, even if several workers share a destination rank. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {f : Config PC}

def workerChoices {W : Nat} (pair : Fin W × Fin W) : Schedule :=
  let a := worker pair.1 pair.2
  [.agent a, .agent a, .agent a]

def workerHistory (p : Params) (pair : Fin p.W × Fin p.W) : History :=
  let a := worker pair.1 pair.2
  [.segment a ∅ ∅, .issued a ⟨a,(midBook pair.1).acquire,.noValue⟩,
    .segment a (reads p pair.1 pair.2) (writes p pair.1 pair.2)]

theorem worker_unique {W : Nat} {x y : Fin W × Fin W}
    (eq : worker x.1 x.2 = worker y.1 y.2) : x = y := by
  simpa only [decode_worker, Prod.mk.eta, Option.some.injEq] using congrArg (decode W) eq

/-- The rank identifies the destination. In that rank's output, the
compact row interval identifies the source, even for an uneven split. -/
theorem writes_unique {x y : Fin p.W × Fin p.W} {q : Addr}
    (a : q ∈ writes p x.1 x.2) (b : q ∈ writes p y.1 y.2) : x = y := by
  obtain ⟨d,s⟩ := x
  obtain ⟨e,t⟩ := y
  obtain ⟨i,j,hi,hj,hx⟩ := a
  obtain ⟨k,l,hk,hl,hy⟩ := b
  have eq := hx.symm.trans hy
  have same : d = e := Fin.ext (Space.global.inj (congrArg Addr.space eq))
  subst e
  have source : s = t := (compact_inj hi hj hk hl (congrArg Addr.offset eq)).1
  rw [source]

set_option maxHeartbeats 1200000 in
/-- The given order determines the exact history extension, including
the acquire of every worker. Only the listed workers retire and only
their compact output cells may change. -/
theorem run_workers
    (ready : ∀ d s : Fin p.W, f.pc (worker d s) = some (.ready .copyAcquire))
    (one : ∀ d : Fin p.W, (f.mem.cell (midMarker d)).readAs .nat = some 1)
    (clear : ∀ q, ¬ InFlight f.trace q)
    (safe : ∀ d s, Shape p d s rows cols)
    (xs : List (Fin p.W × Fin p.W)) (nd : xs.Nodup) :
    ∃ g, Run (plug p rows cols (Grid.launch p sms w)) f (xs.flatMap workerChoices) g ∧
      (∀ pair ∈ xs, g.pc (worker pair.1 pair.2) = none) ∧
      (∀ a, (∀ pair ∈ xs, a ≠ worker pair.1 pair.2) → g.pc a = f.pc a) ∧
      g.pending = f.pending ∧ g.history = f.history ++ xs.flatMap (workerHistory p) ∧
      (∀ q, ¬ InFlight g.trace q) ∧
      (∀ q, (∀ pair ∈ xs, q ∉ writes p pair.1 pair.2) → g.mem.cell q = f.mem.cell q) ∧
      ∀ pair ∈ xs, ∀ i j, i < p.count pair.2 pair.1 → j < p.H →
        g.mem.cell (outAddr pair.1 (cell p.H (p.recvOffset pair.1 pair.2) i j)) =
          CopyGrid.copied (f.mem.cell (recvAddr pair.1 (cell p.H (pair.2.val * p.M) i j))) := by
  have live : ∀ x ∈ xs, f.pc (worker x.1 x.2) = some (.ready .copyAcquire) :=
    fun x _ => ready x.1 x.2
  clear ready
  induction xs generalizing f with
  | nil =>
    exact ⟨f,.nil _,by simp,fun _ _ => rfl,rfl,by simp,clear,fun _ _ => rfl,by simp⟩
  | cons x xs ih =>
    obtain ⟨fresh,distinct⟩ := List.nodup_cons.mp nd
    obtain ⟨m,ran,read⟩ := segment_result (safe x.1 x.2) f.mem
    obtain ⟨mid,left,pc,pending,hist,exec,clean⟩ :=
      worker_step (sms := sms) (w := w) (live x List.mem_cons_self) (one x.1) clear ⟨m,ran⟩
    have eq : m = mid.mem := Option.some.inj (ran.symm.trans exec)
    subst m
    have frame (q : Addr) (off : q ∉ writes p x.1 x.2) :
        mid.mem.cell q = f.mem.cell q :=
      (segment_sound (safe x.1 x.2)).frame _ _ exec q off
    have marks (d : Fin p.W) : (mid.mem.cell (midMarker d)).readAs .nat = some 1 := by
      rw [frame _ (by simp [writes,midMarker,outAddr])]
      exact one d
    have apart (y) (hy : y ∈ xs) : worker x.1 x.2 ≠ worker y.1 y.2 :=
      fun e => fresh (worker_unique (x := x) (y := y) e ▸ hy)
    have later (y) (hy : y ∈ xs) : mid.pc (worker y.1 y.2) = some (.ready .copyAcquire) := by
      rw [pc, Function.update_of_ne (apart y hy).symm]
      exact live y (List.mem_cons_of_mem _ hy)
    obtain ⟨g,right,done,holds,empty,events,last,kept,written⟩ :=
      ih marks clean distinct later
    refine ⟨g, chain left right, ?_, ?_, empty.trans pending, ?_, last, ?_, ?_⟩
    · intro y hy
      rcases List.mem_cons.mp hy with rfl | tail
      · rw [holds _ apart, pc, Function.update_self]
      · exact done y tail
    · intro a untouched
      rw [holds a (fun y hy => untouched y (List.mem_cons_of_mem _ hy)), pc,
        Function.update_of_ne (untouched x List.mem_cons_self)]
    · rw [events,hist,List.flatMap_cons,List.append_assoc]
      rfl
    · intro q off
      exact (kept q (fun y hy => off y (List.mem_cons_of_mem _ hy))).trans
        (frame q (off x List.mem_cons_self))
    · intro y hy i j hi hj
      rcases List.mem_cons.mp hy with rfl | tail
      · rw [kept, read i j hi hj]
        intro z hz conflict
        have same := writes_unique (x := y) (y := z) ⟨i,j,hi,hj,rfl⟩ conflict
        exact fresh (same ▸ hz)
      · rw [written y tail i j hi hj, frame _ (by simp [writes,recvAddr,outAddr])]

#axiomsClean worker_unique
/--
info: Trust assumptions used by worker_unique:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_unique

#axiomsClean writes_unique
/--
info: Trust assumptions used by writes_unique:
  none
-/
#guard_msgs in
#print_trust_assumptions writes_unique

#axiomsClean run_workers
/--
info: Trust assumptions used by run_workers:
  none
-/
#guard_msgs in
#print_trust_assumptions run_workers

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
