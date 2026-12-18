import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedToStore
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedAccess

/-! #1530. Warp zero reads the 32 partials, scans them, broadcasts the
current row end at each iteration and commits the aligned boundaries.
The register contract at release is explicit. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanI32 ScanExec AlignedEntry AlignedLoad AlignedRow AlignedFirstRun
open AlignedLaunch (cta lane start)
open AlignedExec (reg)
open AlignedArrival (arrival pending nextPC)

set_option maxRecDepth 16000
set_option maxHeartbeats 1400000

open OffsetLayout
open AlignedFire (Clean)
open ScanBridge (siteReg)

variable {width : Nat} {x : Input} {counts : Nat → Nat}
  {s : Config Cursor} {cells : CellWrites}

def PhaseReady (A : Nat) (s : Config Cursor) (i : Fin 32) : Prop :=
  s.pc (lane i.val) = some (.ready (released A)) ∧ SecondInput 0 i (s.mem.view (lane i.val))

theorem scan_lane {A : Nat}
    [reading : AlignedOracle.Reading Bool.false A x] (ha : 1 < A) (h : Domain width x) (mc : Represents width counts x)
    (head : AlignedBounds.Headroom A width counts)
    (clean : Clean (kernel A x cells) s 1024) (i : Fin 32) (pc : PhaseReady A s i)
    (partialSum : s.mem.cell (slotAddr i) = .of .int (total (x i) width)) :
    ∃ cs f, Run (kernel A x cells) s cs f ∧ Clean (kernel A x cells) f 1024 ∧
      f.mem.cell (slotAddr i) = .of .int (Route.rowStart A width counts (i.val+1) : Int) ∧
      (∀ p, p ≠ slotAddr i → f.mem.cell p = s.mem.cell p) ∧ Others i.val s f ∧
      f.pc (lane i.val) = some (.ready (afterSecondStore A)) ∧
      carried Bool.false (f.mem.view (lane i.val)).regs =
        carried Bool.false (s.mem.view (lane i.val)).regs := by
  obtain ⟨ev,first,frame,ready,saved⟩ :=
    second_load (A := A) reading.values pc.2
  obtain ⟨m,left,cm,pm,view,other,_cells⟩ :=
    load_cell (region := "psum") (off := i.val) (id := secondId) (next := secondResume A)
      clean pc.1 rfl partialSum first frame
  obtain ⟨out,cut,frame',saved'⟩ := to_store ha h mc head ready
  rw [← view] at cut frame'
  obtain ⟨f,right,cf,pf,rf,rest,stored,others⟩ :=
    store_cell (id := secondStoreId) (w := i) (pc := loaded A i (total (x i) width))
      cm pm ⟨siteReg secondId "_result",_,rfl⟩ cut frame'
  exact ⟨_,f,append left right,cf,stored,fun p ne => (others p ne).trans (congrFun _cells p),
    other.trans rest,pf,by rw [rf]; exact saved'.trans saved⟩

def PhaseResult (A : Nat) (s f : Config Cursor) (counts : Nat → Nat) (width : Nat) (k : Nat) : Prop :=
  (∀ i : Fin 32, i.val < k →
    f.mem.cell (slotAddr i) = .of .int (Route.rowStart A width counts (i.val+1) : Int) ∧
    f.pc (lane i.val) = some (.ready (afterSecondStore A))) ∧
  (∀ p, (∀ i : Fin 32, i.val < k → p ≠ slotAddr i) → f.mem.cell p = s.mem.cell p) ∧
  (∀ t, k ≤ t → f.pc (lane t) = s.pc (lane t) ∧
    (f.mem.view (lane t)).regs = (s.mem.view (lane t)).regs) ∧
  (∀ t, carried Bool.false (f.mem.view (lane t)).regs = carried Bool.false (s.mem.view (lane t)).regs)

/-- A single execution, one load and store per lane, with the other warps
undisturbed. The bindings at phase entry are a hypothesis. -/
theorem scan_warp {A : Nat}
    [reading : AlignedOracle.Reading Bool.false A x] (ha : 1 < A) (h : Domain width x) (mc : Represents width counts x)
    (head : AlignedBounds.Headroom A width counts)
    (clean : Clean (kernel A x cells) s 1024) (ready : ∀ i, PhaseReady A s i)
    (slots : ∀ i, s.mem.cell (slotAddr i) = .of .int (total (x i) width))
    (k : Nat) (hk : k ≤ 32) :
    ∃ cs f, Run (kernel A x cells) s cs f ∧ Clean (kernel A x cells) f 1024 ∧
      PhaseResult A s f counts width k := by
  induction k with
  | zero =>
    exact ⟨[],s,.nil _,clean,fun _ h => (Nat.not_lt_zero _ h).elim,fun _ _ => rfl,
      fun _ _ => ⟨rfl,rfl⟩,fun _ => rfl⟩
  | succ k ih =>
    let i : Fin 32 := ⟨k,hk⟩
    obtain ⟨_,m,left,cm,before,mem,afterReg,target⟩ := ih (by omega)
    obtain ⟨pc,regs⟩ := afterReg k le_rfl
    have live : PhaseReady A m i := by
      refine ⟨pc.trans (ready i).1,?_⟩
      obtain ⟨a,b,c,d,e⟩ := (ready i).2
      constructor <;> rw [show i.val = k from rfl,regs] <;> assumption
    have cell : m.mem.cell (slotAddr i) = .of .int (total (x i) width) := by
      refine (mem _ ?_).trans (slots i)
      intro j hj
      simp [slotAddr,i,show k ≠ j.val by omega]
    obtain ⟨_,f,right,cf,value,same,other,hit,kept⟩ := scan_lane ha h mc head cm i live cell
    refine ⟨_,f,append left right,cf,?_,?_,?_,?_⟩
    · intro j hj
      by_cases eq : j = i
      · subst j; exact ⟨value,hit⟩
      have ne : j.val ≠ i.val := fun e => eq (Fin.ext e)
      obtain ⟨was,done⟩ := before j (by change j.val ≠ k at ne; omega)
      exact ⟨(same _ (by simp [slotAddr,ne])).trans was,(other j.val ne).1.trans done⟩
    · intro p ne
      exact (same p (ne i (Nat.lt_succ_self _))).trans (mem p (fun j hj => ne j (by omega)))
    · intro t ht
      have pass := other t (by change t ≠ k; omega)
      have prev := afterReg t (by omega)
      exact ⟨pass.1.trans prev.1,pass.2.trans prev.2⟩
    · intro t
      by_cases e : t = i.val
      · subst t; exact kept.trans (target _)
      rw [(other t e).2,target]

#axiomsClean scan_lane
/--
info: Trust assumptions used by scan_lane:
  none
-/
#guard_msgs in
#print_trust_assumptions scan_lane

#axiomsClean scan_warp
/--
info: Trust assumptions used by scan_warp:
  none
-/
#guard_msgs in
#print_trust_assumptions scan_warp

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
