import bench.tilelang.overlap.gemm_reducescatter.Kernels
import bench.nanogpt.allreduce.triton_dist.Contract
import bench.dist.tutorials.T06.Proofs.HostShardSweep
import bench.dist.tutorials.T06.Proofs.HostShardStreamSound
import VeriTile.Dist.ScopeCheck
import VeriTile.Dist.Roster
import VeriTile.Dist.Spec.ReduceScatter

/-! #294. Exact-real two-phase single-node model. Each
destination owns one output cell. Its input slots contain the partial
products scattered by the other ranks and itself. The upstream overlap
does not establish this snapshot in the signed model. -/
namespace VeriTile.Bench.TileScale.GemmReduceScatter
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Bench.T06.HostShard.Stream.Sweep
open private Inv startInv keepInv retire from bench.dist.tutorials.T06.Proofs.HostShardSweep
open Classical
noncomputable section

variable {n k : Nat}

open VeriTile.TileLang.Scale

/-- Move rank 0's T4 counter to rank 1, where both CTAs now update it.
Both issue the original GPU release ADD. Neither performs an acquire. -/
def sharedCounter : Option ScopeReliance := do
  let count : Addr := ⟨.global 1, ⟨"counter"⟩, 0⟩
  let update := fun (r : Rank) => Mem.lower .tileScale71e7145 .atomAdd "gpu" "release"
    { issuer := .rank r, cells := [count], src := [], dst := [], word := count }
  let some (.lanes [[writer]]) := update 0 | none
  let some (.lanes [[reader]]) := update 1 | none
  return ⟨⟨.global 0, ⟨"C"⟩, 0⟩, (.rank 0, writer), (.rank 1, reader)⟩

theorem shared_counter_scope :
    let p : Addr := ⟨.global 1, ⟨"counter"⟩, 0⟩
    let add := Event.access .update p (.atomic .gpu .release)
    sharedCounter = some ⟨⟨.global 0, ⟨"C"⟩, 0⟩, (.rank 0, add), (.rank 1, add)⟩ ∧
    sharedCounter.map (fun r => scopeConsistent .ownRank [r]) = some Bool.false :=
  ⟨rfl, by decide⟩

/-- Scope control only. Give the second ADD an acquire side, keep the
counter and both CTA indices fixed, and vary only the reader's rank. -/
private def counterScope (readerRank : Rank) : Option Bool := do
  let count : Addr := ⟨.global 0, ⟨"counter"⟩, 0⟩
  let writer : Agent := .cta ⟨0, [0]⟩
  let reader : Agent := .cta ⟨readerRank, [1]⟩
  let update := fun issuer order => Mem.lower .tileScale71e7145 .atomAdd "gpu" order
    { issuer := issuer, cells := [count], src := [], dst := [], word := count }
  let some (.lanes [[w]]) := update writer "release" | none
  let some (.lanes [[r]]) := update reader "acq_rel" | none
  return scopeConsistent .ownRank [⟨⟨.global 0, ⟨"C"⟩, 0⟩, (writer, w), (reader, r)⟩]

theorem local_counter_acq_rel : counterScope 0 = some Bool.true := by decide

theorem cross_rank_counter_acq_rel : counterScope 1 = some Bool.false := by decide

private theorem reachable {j : Job} (ind : Independent j) {m cs f}
    (run : Run j.launch (j.launch.initial m) cs f) : Inv j m f := by
  have start := startInv j m
  generalize eq : j.launch.initial m = s at run start
  clear eq
  induction run with
  | nil => exact start
  | cons st _ ih => exact ih (keepInv ind start st)

private theorem no_fault {j : Job} (ind : Independent j) (m : DistState)
    (cs : Schedule) (f : Config Unit) (run : Run j.launch (j.launch.initial m) cs f) :
    ¬ Fault j.launch f := by
  obtain ⟨pc,empty,log,_⟩ := reachable ind run
  rintro (⟨a,cur,here,stuck,_⟩ | ⟨o,mem,_⟩)
  · rcases pc a with off | ⟨ha,ready⟩
    · rw [off] at here; cases here
    have tr : f.trace = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro x hit
      obtain ⟨o,seen,ev⟩ := List.mem_filterMap.mp hit
      obtain ⟨b,_,rfl⟩ := log o seen
      cases ev
    apply stuck
    refine ⟨retire j f a,step.segment (seg := part a (j.reads a) (j.writes a) (j.eval a))
      (mem := (retire j f a).mem) ready rfl rfl ?_ rfl⟩
    intro p hit
    exact ⟨ind.access a ha p hit,by simp [tr,InFlight,Transfer.pending]⟩
  · simp [empty] at mem

private theorem sweep_sound {j : Job} (ind : Independent j)
    (active : ∀ a ∈ j.lanes, ∃ c : Cta, a = .cta c ∧ c.pid.length = 1)
    (fp : ∀ a, (part a (j.reads a) (j.writes a) (j.eval a)).FootprintSound) :
    SoundLaunch j.launch where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := fun a _ => fp a
  pidLength := by
    intro a c h e
    simp [Job.launch] at h
    obtain ⟨d,rfl,hd⟩ := active a h
    cases e
    exact hd
  groups := by intro a pc s h t k eq; cases eq
  nestedPath := by
    intro s cs f run x hx y hy a px py
    obtain ⟨_,_,log,_⟩ := reachable ind run
    obtain ⟨b,hb,rfl⟩ := log x hx
    obtain ⟨d,_,rfl⟩ := log y hy
    obtain ⟨c,rfl,_⟩ := active b hb
    simp only [Occurrence.program?, Option.some.injEq] at px py
    subst a d
    exact Or.inl rfl
  uniqueThreadPath := by
    intro s cs f run x hx y hy c g t h
    obtain ⟨_,_,log,_⟩ := reachable ind run
    obtain ⟨b,hb,rfl⟩ := log x hx
    obtain ⟨d,rfl,_⟩ := active b hb
    cases h
  rosters := by
    apply Launch.BarrierFree.rosters
    rintro x ⟨a,pc,s,h,t,k,e,_⟩
    cases e

def lane (r : Fin n) : Agent := .cta ⟨r.val,[0]⟩
def slot (r q : Fin n) : Addr := ⟨.global r.val,⟨"scattered"⟩,q.val⟩
def out (r : Fin n) : Addr := ⟨.global r.val,⟨"result"⟩,0⟩

def scalar (v : MemCell) : ℝ :=
  match v.readAs .real with
  | some (some x) => x
  | _ => 0

/-- T6 L187–196. Starting at offset one from the destination, left fold
the remaining slices, wrapping modulo the number of local ranks. -/
def reduce (r : Fin n) (m : DistState) : ℝ :=
  (ringOrder n r).eval (fun q => scalar (m.cell (slot r q)))

def job (n : Nat) (w : CellWrites) : Job where
  lanes := (List.finRange n).map lane
  reads a := {p | ∃ r q : Fin n, a = lane r ∧ p = slot r q}
  writes a := {p | ∃ r : Fin n, a = lane r ∧ p = out r}
  eval a m := {m with cell := fun _ =>
    if h : a.rankOf < n then MemCell.real (reduce ⟨a.rankOf,h⟩ m) else 0}
  cells := w

variable (w : CellWrites)

theorem lane_mem (r : Fin n) : lane r ∈ (job n w).lanes :=
  List.mem_map.mpr ⟨r, by simp, rfl⟩

theorem eval_lane (r : Fin n) (m : DistState) :
    ((job n w).eval (lane r) m).cell (out r) = MemCell.real (reduce r m) := by
  simp only [job,lane,Agent.rankOf,dif_pos r.isLt]

theorem independent (n : Nat) : Independent (job n w) where
  access := by
    rintro a _ p (⟨r,q,_,rfl⟩ | ⟨r,_,rfl⟩) <;> exact ⟨trivial,Or.inr rfl⟩
  inputs := by
    rintro a _ b _ p ⟨r,q,_,rfl⟩ ⟨s,_,he⟩
    have ne := congrArg Addr.region he
    exact (by decide : (⟨"scattered"⟩ : RegionName) ≠ ⟨"result"⟩) ne
  unique := by
    rintro a _ b _ p ⟨r,rfl,rfl⟩ ⟨s,rfl,he⟩
    have eq : r = s := Fin.ext (Space.global.inj (congrArg Addr.space he))
    subst s
    rfl
  depends := by
    rintro a _ s t h p ⟨r,rfl,rfl⟩
    rw [eval_lane,eval_lane]
    have slots : (fun q => scalar (s.cell (slot r q))) =
        (fun q => scalar (t.cell (slot r q))) := by
      funext q
      rw [h _ ⟨r,q,rfl,rfl⟩]
    rw [reduce,reduce,slots]

private theorem rank_sound {j : Job} (ind : Independent j)
    (ranks : j.lanes = (List.finRange n).map lane)
    (output : ∀ a p, p ∈ j.writes a →
      a ∈ j.lanes ∧ ∃ r name offset, p = ⟨.global r,name,offset⟩) : SoundLaunch j.launch := by
  apply sweep_sound ind
  · intro a ha
    rw [ranks] at ha
    obtain ⟨r,_,rfl⟩ := List.mem_map.mp ha
    exact ⟨_,rfl,rfl⟩
  intro a
  by_cases ha : a ∈ j.lanes
  · have lanes := ha
    rw [ranks] at ha
    obtain ⟨r,_,rfl⟩ := List.mem_map.mp ha
    apply part_sound
    · intro p hp
      obtain ⟨_,_,_,rfl⟩ := (output _ p hp).2
      exact ViewName.visible_global _ _ _ _
    exact ind.depends _ lanes
  have hw : j.writes a = ∅ := by
    apply Set.eq_empty_of_forall_notMem
    exact fun p hp => ha (output a p hp).1
  rw [hw]
  have idRun : ∀ s, (part a (j.reads a) ∅ (j.eval a)).run s = some s := by
    intro s
    simp [part]
  constructor
  · intro s t h p hp
    rw [idRun] at h
    cases h
    rfl
  · intro s t h
    rw [idRun] at h
    cases h
    exact ⟨⟨s.view a,(s.setView_view a).symm⟩,fun _ _ _ => rfl⟩
  · intro s t _ hl
    refine ⟨rfl,rfl,?_⟩
    intro u h
    rw [idRun] at h
    cases h
    exact ⟨t,idRun t,fun _ h => False.elim h,hl⟩

theorem sound (n : Nat) : SoundLaunch (job n w).launch := by
  apply rank_sound (n:=n) (independent w n) rfl
  rintro a p ⟨r,rfl,rfl⟩
  exact ⟨lane_mem w r,_,_,_,rfl⟩

variable (A : RankTensor n (TileIndex [n * 1,k])) (B : RankTensor n (TileIndex [k,1]))

def partialProduct (r q : Fin n) : ℝ :=
  ∑ i : Fin k, A q (finProdFinEquiv (r,(0 : Fin 1)), i, PUnit.unit) *
    B q (i,0,PUnit.unit)

def target (f : Config Unit) : Prop :=
  ∀ r : Fin n, f.mem.cell (out r) =
    MemCell.real (gemmReduceScatter (m:=1) (fun r _ => ringOrder n r) A B r (0,0,PUnit.unit))

theorem after_scatter (s : DistState)
    (input : ∀ r q : Fin n, s.cell (slot r q) = MemCell.real (partialProduct A B r q)) :
    ImplementsAll (job n w).launch s (target A B) ∧ Completes (job n w).launch s := by
  have ind := independent w n
  obtain ⟨drf,⟨cs,f,run,done⟩,res⟩ := ind.refines s
  refine ⟨⟨⟨sound w n,drf,no_fault ind s⟩,?_⟩,⟨cs,f,run,done,drf cs f run⟩⟩
  intro sched final hr hc r
  rw [(res sched final hr).2 hc]
  change (job n w).result s (out r) = _
  have write : out r ∈ (job n w).writes (lane r) := ⟨r,rfl,rfl⟩
  have owned : ∃ a ∈ (job n w).lanes, out r ∈ (job n w).writes a :=
    ⟨_,lane_mem w r,write⟩
  have actor := ind.unique _ owned.choose_spec.1 _ (lane_mem w r) _ owned.choose_spec.2 write
  rw [Job.result,dif_pos owned,actor,eval_lane,gemmReduceScatter_apply]
  have cells : (fun q => scalar (s.cell (slot r q))) = partialProduct A B r := by
    funext q
    rw [input]
    rfl
  rw [reduce,cells]
  rfl

example : (ringOrder 4 2).leaves = [3,0,1,2] := by decide
#axiomsClean after_scatter
#axiomsClean shared_counter_scope
#axiomsClean local_counter_acq_rel
#axiomsClean cross_rank_counter_acq_rel
#print_trust_assumptions after_scatter

/-- Row-major input coordinates of the one-column, one-row-per-destination model. -/
def leftCell (r q : Fin n) (i : Fin k) : Addr :=
  ⟨.global q.val,⟨"A"⟩,r.val * k + i.val⟩

def rightCell (q : Fin n) (i : Fin k) : Addr :=
  ⟨.global q.val,⟨"B"⟩,i.val⟩

def dot (k : Nat) (m : DistState) (r q : Fin n) : ℝ :=
  ∑ i : Fin k, scalar (m.cell (leftCell r q i)) * scalar (m.cell (rightCell q i))

/-- One source CTA per rank computes its local products and writes one
distinct slice at each destination. These are synchronous segment writes. -/
def stage (n k : Nat) (w : CellWrites) : Job where
  lanes := (List.finRange n).map lane
  reads a := {p | ∃ q : Fin n, a = lane q ∧ ∃ i : Fin k,
    (∃ r : Fin n, p = leftCell r q i) ∨ p = rightCell q i}
  writes a := {p | ∃ r q : Fin n, a = lane q ∧ p = slot r q}
  eval _ m := {m with cell := fun p => match p.space with
    | .global r => if hr : r < n then
        if hq : p.offset < n then MemCell.real (dot k m ⟨r,hr⟩ ⟨p.offset,hq⟩)
        else 0
      else 0
    | _ => 0}
  cells := w

theorem eval_stage (r q : Fin n) (m : DistState) :
    ((stage n k w).eval (lane q) m).cell (slot r q) = MemCell.real (dot k m r q) := by
  simp only [stage,slot,dif_pos r.isLt,dif_pos q.isLt]

theorem stage_independent (n k : Nat) : Independent (stage n k w) where
  access := by
    rintro a _ p (⟨q,_,i,(⟨r,rfl⟩ | rfl)⟩ | ⟨r,q,_,rfl⟩) <;> exact ⟨trivial,Or.inr rfl⟩
  inputs := by
    rintro a _ b _ p ⟨q,_,i,(⟨r,rfl⟩ | rfl)⟩ ⟨s,t,_,he⟩
    · exact (by decide : (⟨"A"⟩ : RegionName) ≠ ⟨"scattered"⟩) (congrArg Addr.region he)
    · exact (by decide : (⟨"B"⟩ : RegionName) ≠ ⟨"scattered"⟩) (congrArg Addr.region he)
  unique := by
    rintro a _ b _ p ⟨r,q,rfl,rfl⟩ ⟨s,t,rfl,he⟩
    have eq : q = t := Fin.ext (congrArg Addr.offset he)
    subst t
    rfl
  depends := by
    rintro a _ s t h p ⟨r,q,rfl,rfl⟩
    rw [eval_stage,eval_stage]
    apply congrArg MemCell.real
    apply Finset.sum_congr rfl
    intro i _
    rw [h _ ⟨q,rfl,i,Or.inl ⟨r,rfl⟩⟩,h _ ⟨q,rfl,i,Or.inr rfl⟩]

def initialData (s : DistState) : Prop :=
  (∀ (r q : Fin n) (i : Fin k), s.cell (leftCell r q i) =
    MemCell.real (A q (finProdFinEquiv (r,(0 : Fin 1)),i,PUnit.unit))) ∧
  (∀ (q : Fin n) (i : Fin k), s.cell (rightCell q i) = MemCell.real (B q (i,0,PUnit.unit)))

/-- The second phase starts from the completed first phase. This bulk
boundary is explicit. It is not inferred from T4's release-only counter
or from the stream join local to a destination in T6. -/
theorem two_phase (s : DistState) (input : initialData A B s) :
    Completes (stage n k w).launch s ∧
    ImplementsAll (stage n k w).launch s (fun mid =>
      ImplementsAll (job n w).launch mid.mem (target A B) ∧ Completes (job n w).launch mid.mem) := by
  have ind := stage_independent w n k
  obtain ⟨drf,⟨cs,f,run,done⟩,res⟩ := ind.refines s
  have active : ∀ q : Fin n, lane q ∈ (stage n k w).lanes := lane_mem w
  have well : SoundLaunch (stage n k w).launch := by
    apply rank_sound (n:=n) ind rfl
    rintro a p ⟨r,q,rfl,rfl⟩
    exact ⟨active q,_,_,_,rfl⟩
  refine ⟨⟨cs,f,run,done,drf cs f run⟩,⟨well,drf,no_fault ind s⟩,?_⟩
  intro sched final hr hc
  apply after_scatter
  intro r q
  rw [(res sched final hr).2 hc]
  change (stage n k w).result s (slot r q) = _
  have write : slot r q ∈ (stage n k w).writes (lane q) := ⟨r,q,rfl,rfl⟩
  have owned : ∃ a ∈ (stage n k w).lanes, slot r q ∈ (stage n k w).writes a :=
    ⟨_,active q,write⟩
  have actor := ind.unique _ owned.choose_spec.1 _ (active q) _ owned.choose_spec.2 write
  rw [Job.result,dif_pos owned,actor,eval_stage]
  apply congrArg MemCell.real
  apply Finset.sum_congr rfl
  intro i _
  rw [input.1 r q i,input.2 q i]
  rfl

#axiomsClean two_phase
#print_trust_assumptions two_phase

/-- Each rank contributes its (one-based) rank number. Inputs on the
two ranks differ. Output and scatter cells both start at minus seven. -/
def fixture (s : DistState) : DistState :=
  {s with numRanks := 2, cell := fun p =>
    if p.region = ⟨"A"⟩ then match p.space with
      | .global q => MemCell.real (q + 1)
      | _ => 0
    else if p.region = ⟨"B"⟩ then MemCell.real 1 else MemCell.real (-7)}

theorem two_rank_run (s : DistState) :
    (∀ r : Fin 2, (fixture s).cell (out r) = MemCell.real (-7)) ∧
    ∃ cs mid ds final,
      Run (stage 2 1 w).launch ((stage 2 1 w).launch.initial (fixture s)) cs mid ∧
      Complete mid ∧ Run (job 2 w).launch ((job 2 w).launch.initial mid.mem) ds final ∧
      Complete final ∧ ∀ r : Fin 2, final.mem.cell (out r) = MemCell.real 3 := by
  refine ⟨fun _ => rfl,?_⟩
  have input : initialData (n:=2) (k:=1) (fun q _ => q.val + 1) (fun _ _ => 1)
      (fixture s) := ⟨fun _ _ _ => rfl,fun _ _ => rfl⟩
  obtain ⟨⟨cs,mid,run,done,_⟩,_,all⟩ := two_phase w _ _ _ input
  obtain ⟨⟨_,correct⟩,ds,final,run',done',_⟩ := all cs mid run done
  refine ⟨cs,mid,ds,final,run,done,run',done',?_⟩
  intro r
  rw [correct ds final run' done' r,gemmReduceScatter_eq_sum_of_covers _ _ _ _ _ _
    (ringOrder_covers 2 r)]
  norm_num [Fin.sum_univ_two]

#axiomsClean two_rank_run
#print_trust_assumptions two_rank_run

end
end VeriTile.Bench.TileScale.GemmReduceScatter
