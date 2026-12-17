import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBatch
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSegment
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedFire

/-! D2 (#1530). Issue and fire a scalar load or a partial-sum
store in either scan phase. Both two-step runs preserve the first barrier count
and the other lanes' cursors and registers. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExec AlignedEntry AlignedLoad AlignedFirstRun
open AlignedLaunch (cta lane start)
open AlignedFire (Clean)

set_option maxRecDepth 16000
set_option maxHeartbeats 1400000

variable {A : Nat} {x : Input} {cells : CellWrites} {s : Config Cursor} {t j : Nat}
  {v : Int} {out : Prefix}

theorem load_cell {off id : Nat} {region : RegionName} {pc next : Cursor}
    (clean : Clean (kernel A x cells) s j)
    (ready : s.pc (lane t) = some (.ready pc))
    (ret : pc.returned = none)
    (value : s.mem.cell ⟨.global 0,region,off⟩ = .of .int v)
    (cut : pc.prepare (args cta 2 (AlignedOracle.oracle Bool.false x A) t)
      (s.mem.view (lane t)) = some ⟨out,some (loadSiteGroup id ⟨.global 0,region,off⟩,
        next)⟩)
    (mem : out.state.mem = (s.mem.view (lane t)).mem) :
    ∃ f, Run (kernel A x cells) s [.agent (lane t),.agent (lane t)] f ∧
      Clean (kernel A x cells) f j ∧ f.pc (lane t) = some (.ready (next.resume (loadSiteGroup id ⟨.global 0,region,off⟩)
        [some (.of .int v)])) ∧
      f.mem.view (lane t) = out.state ∧ Others t s f ∧ f.mem.cell = s.mem.cell := by
  let l := kernel A x cells
  obtain ⟨m,rs,ws,issue,hist,pend,wait,same,view,other⟩ := AlignedSegment.issue
    (l := l) rfl (fun _ => rfl) ready clean.2.1 (.inl ret) rfl cut mem
  have eq : m.trace = s.trace := by simp [Machine.trace,hist,Occurrence.event?]
  let q : Addr := ⟨.global 0,region,off⟩
  let e := (loadSiteGroup id q).head.emission (lane t)
  have access : e.event.AccessibleBy l.symm e.actor := by
    intro kind p mode h
    obtain ⟨rfl,rfl,rfl⟩ := Prod.mk.inj (List.mem_singleton.mp h)
    exact ⟨True.intro, Or.inl rfl⟩
  have fired : Fire l m.toMachine e m.mem m.pending (some (.of .int v)) := by
    have load : m.mem.cell q = .of .int v := (congrFun same q).trans value
    rw [← load]
    exact .load (lane t) q (.atomic .gpu .relaxed)
  obtain ⟨f,fire,hist',empty,atPC,post,rest⟩ :=
    AlignedFire.one wait rfl (pend.trans clean.1) (eq.symm ▸ clean.2.1) access fired
  refine ⟨f,.cons issue (.cons fire (.nil _)),?_,atPC,post ▸ view,?_,post ▸ same⟩
  · apply AlignedFire.advance (t := t) (rs := rs) (ws := ws) (e := e) clean _ empty .access
    rw [hist',hist,List.append_assoc]
    rfl
  · intro i ne
    rw [post,rest i ne]
    exact other i ne

theorem store_cell {id : Nat} {pc next : Cursor} {w : Fin 32} {incl : Int}
    (clean : Clean (kernel A x cells) s j)
    (ready : s.pc (lane t) = some (.ready pc))
    (ret : ∃ (r : RegName) (u : Int), pc.returned = some (⟨r,.int,[]⟩, [(0,.of .int u)]))
    (cut : pc.prepare (args cta 2 (AlignedOracle.oracle Bool.false x A) t)
      (s.mem.view (lane t)) = some ⟨out,some (storeSiteGroup id
        (slotAddr w) incl, next)⟩)
    (mem : out.state.mem = (s.mem.view (lane t)).mem) :
    ∃ f, Run (kernel A x cells) s [.agent (lane t),.agent (lane t)] f ∧
      Clean (kernel A x cells) f j ∧ f.pc (lane t) = some (.ready next) ∧
      (f.mem.view (lane t)).regs = out.state.regs ∧ Others t s f ∧
      f.mem.cell (slotAddr w) = .of .int incl ∧ ∀ p, p ≠ slotAddr w → f.mem.cell p = s.mem.cell p := by
  let l := kernel A x cells
  obtain ⟨m,rs,ws,issue,hist,pend,wait,same,view,other⟩ := AlignedSegment.issue
    (l := l) rfl (fun _ => rfl) ready clean.2.1
      (.inr ret) rfl cut mem
  have eq : m.trace = s.trace := by simp [Machine.trace,hist,Occurrence.event?]
  let e := (storeSiteGroup id (slotAddr w) incl).head.emission (lane t)
  have access : e.event.AccessibleBy l.symm e.actor := by
    intro kind p mode h
    obtain ⟨rfl,rfl,rfl⟩ := Prod.mk.inj (List.mem_singleton.mp h)
    exact accessibleAt_global_symmAll (a := lane t) (r := "psum") (off := w.val)
  have fired : Fire l m.toMachine e (cells.put m.mem (slotAddr w) (.of .int incl)) m.pending none :=
    .store (lane t) (slotAddr w) (.atomic .gpu .relaxed) (.of .int incl)
  obtain ⟨f,fire,hist',empty,atPC,post,rest⟩ :=
    AlignedFire.one wait rfl (pend.trans clean.1) (eq.symm ▸ clean.2.1) access fired
  have frame (i : Nat) : (f.mem.view (lane i)).regs = (m.mem.view (lane i)).regs := by
    rw [post]
    exact (congrArg BlockState.regs (cells.local_frame _ _ _ _)).symm
  refine ⟨f,.cons issue (.cons fire (.nil _)),?_,atPC,?_,?_,?_,?_⟩
  · apply AlignedFire.advance (t := t) (rs := rs) (ws := ws) (e := e) clean _ empty .access
    rw [hist',hist,List.append_assoc]
    rfl
  · rw [frame,view]
  · intro i ne
    rw [frame,rest i ne]
    exact other i ne
  · rw [post,cells.read_same]
  · intro p ne
    rw [post,cells.read_other _ _ _ _ ne,same]

/-- The next segment will consume the word actually read from the input
cell. The lane view still reflects the preceding segment at this point. -/
theorem read {off : Nat}
    (clean : Clean (kernel A x cells) s j)
    (ready : s.pc (lane t) = some (.ready (start 32 A)))
    (value : s.mem.cell ⟨.global 0,"out",off⟩ = .of .int v)
    (cut : (start 32 A).prepare (args cta 2 (AlignedOracle.oracle Bool.false x A) t)
      (s.mem.view (lane t)) = some ⟨out,some (loadSiteGroup (loadId Bool.false) ⟨.global 0,"out",off⟩,
        resumePC Bool.false "loc" "psum" A storage)⟩)
    (mem : out.state.mem = (s.mem.view (lane t)).mem) :
    ∃ f, Run (kernel A x cells) s [.agent (lane t),.agent (lane t)] f ∧
      Clean (kernel A x cells) f j ∧ f.pc (lane t) = some (.ready (afterRead v A)) ∧
      f.mem.view (lane t) = out.state ∧ Others t s f ∧ f.mem.cell = s.mem.cell := by
  exact load_cell (region := "out") (id := loadId Bool.false) (next := resumePC Bool.false
    "loc" "psum" A storage) clean ready rfl value cut mem

/-- The store writes the designated warp slot and no other cell.
The returned cursor is ready to prepare the first CTA arrival. -/
theorem write {w : Fin 32} {incl : Int}
    (clean : Clean (kernel A x cells) s j)
    (ready : s.pc (lane t) = some (.ready (afterRead v A)))
    (cut : (afterRead v A).prepare (args cta 2 (AlignedOracle.oracle Bool.false x A) t)
      (s.mem.view (lane t)) = some ⟨out,some (storeSiteGroup (AlignedPartial.storeId Bool.false)
        (slotAddr w) incl, (AlignedStoreRun.after A))⟩)
    (mem : out.state.mem = (s.mem.view (lane t)).mem) :
    ∃ f, Run (kernel A x cells) s [.agent (lane t),.agent (lane t)] f ∧
      Clean (kernel A x cells) f j ∧ f.pc (lane t) = some (.ready (AlignedStoreRun.after A)) ∧
      (f.mem.view (lane t)).regs = out.state.regs ∧ Others t s f ∧
      f.mem.cell (slotAddr w) = .of .int incl ∧ ∀ p, p ≠ slotAddr w → f.mem.cell p = s.mem.cell p := by
  exact store_cell (id := AlignedPartial.storeId Bool.false) clean ready
    ⟨ScanBridge.siteReg (loadId Bool.false) "_result",v,rfl⟩ cut mem


#axiomsClean load_cell
/--
info: Trust assumptions used by load_cell:
  none
-/
#guard_msgs in
#print_trust_assumptions load_cell

#axiomsClean store_cell
/--
info: Trust assumptions used by store_cell:
  none
-/
#guard_msgs in
#print_trust_assumptions store_cell

#axiomsClean read
/--
info: Trust assumptions used by read:
  none
-/
#guard_msgs in
#print_trust_assumptions read

#axiomsClean write
/--
info: Trust assumptions used by write:
  none
-/
#guard_msgs in
#print_trust_assumptions write

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
