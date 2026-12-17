import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedScan
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWideBase

/-! Check each access of the compiled scan against the actual outer
segment footprint. The inner partial sums are reserved on the owning
rank. The output scan never writes out_splits. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

open ScanIter ScanLanes ScanExec ScanWitnesses
open VeriTile.Dist.Frontend.TritonDist
open private ExecInvAt ExecInvAt.init ExecInvAt.step LaneExecInv StructInv
  ExecInvAt.laneOk ExecInvAt.struct StructInv.noPending StructInv.onlyScanPc
  from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanLanes

/-- Only the two public tables and rank-local scratch can be touched. -/
inductive ScanAccess (cfg : ScanConfig) : Addr → AccessKind → Prop
  | input (j : Nat) (h : j < cfg.nsplits) : ScanAccess cfg (cfg.outsAddr j) .load
  | output (j : Nat) (h : j < cfg.nsplits) : ScanAccess cfg (cfg.locAddr j) .store
  | readTmp (j : Nat) : ScanAccess cfg (cfg.psumAddr j) .load
  | writeTmp (j : Nat) : ScanAccess cfg (cfg.psumAddr j) .store

variable {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
  {reach : ShmemReach} {cells : CellWrites} {s u : Config ScanCursor}
  {phase : Nat → Option LanePhase} {ch : Choice}

/-- Carry the valid-lane guard across the pending load of the carry.
The final store after this load has no additional predicate. -/
private def Guarded (cfg : ScanConfig) (ph : Nat → Option LanePhase) : Prop :=
  ∀ t < cfg.threadCount, ∀ i, ph t = some (.afterP3Carry i) →
    (i * cfg.numWarps + t / 32) * 32 + t % 32 < cfg.nsplits

private theorem next_guard {ph : Nat → Option LanePhase}
    (inv : ExecInvAt cfg x oracle reach cells u ph) (prev : Guarded cfg phase)
    (t : Nat) (same : ∀ a ≠ t, ph a = phase a)
    (changed : ph t = phase t ∨ ph t = none ∨
      ∃ sc, u.pc (.thread cfg.cta 0 t) = some (.ready sc)) : Guarded cfg ph := by
  intro a ha i eq
  by_cases h : a = t
  · subst a
    rcases changed with same | none | ⟨sc,hpc⟩
    · exact prev t ha i (same.symm.trans eq)
    · rw [none] at eq; cases eq
    have lane := ExecInvAt.laneOk inv t ha
    rw [eq] at lane
    rcases lane.2 with ⟨_,_,_,ok⟩ | ⟨_,_,_,_,_,_,wait,_,_⟩
    · have bound : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) :=
        ok.regs.2.1
      omega
    · rw [hpc] at wait; cases wait
  · exact prev a ha i ((same _ h).symm.trans eq)

private theorem cut_access {t : Nat} {p next : LanePhase} {g : SiteGroup} {ls}
    (guarded : ∀ i, p = .afterP3Carry i → (i * cfg.numWarps + t / 32) * 32 + t % 32 < cfg.nsplits)
    (cut : nextCut cfg x t p = .emit g next ls) (q : Addr) (k : AccessKind) (m : Mode)
    (access : (Occurrence.issued (.thread cfg.cta 0 t)
      (g.head.emission (.thread cfg.cta 0 t))).access q k m) : ScanAccess cfg q k := by
  cases p <;> simp only [nextCut, firstCutOfIter] at cut <;>
    (try split_ifs at cut) <;> cases cut <;>
    simp only [loadSiteGroup, storeSiteGroup, syncArrGroup, syncWaitGroup,
      Occurrence.access, SiteEvent.emission, Event.accesses, Bump.accesses,
      ScanConfig.barCounter, List.mem_singleton, Prod.mk.injEq, List.not_mem_nil] at access
  all_goals
    obtain ⟨rfl,rfl,rfl⟩ := access
    first
    | exact .readTmp _
    | exact .writeTmp _
    | exact .input _ (by omega)
    | exact .output _ (by omega)
    | exact .output _ (guarded _ rfl)

private def AllCovered (cfg : ScanConfig) (h : History) : Prop :=
  ∀ o ∈ h, ∀ q k m, o.access q k m → ScanAccess cfg q k

private theorem covers_step (inv : ExecInvAt cfg x oracle reach cells s phase)
    (guarded : Guarded cfg phase) (old : AllCovered cfg s.history)
    (mv : step (scanLanesLaunch cfg oracle reach cells) s ch u) :
    AllCovered cfg u.history := by
  cases mv with
  | @segment a sc seg mem atPC code _ _ _ =>
    obtain ⟨t,ht,rfl⟩ := StructInv.onlyScanPc (ExecInvAt.struct inv) a (by simp [atPC])
    have lane := ExecInvAt.laneOk inv t ht
    cases eq : phase t with
    | none => rw [eq] at lane; rw [lane.2] at atPC; cases atPC
    | some p =>
      rw [eq] at lane
      rcases lane.2 with ⟨sc',here,own,_⟩ | ⟨_,_,_,_,_,_,here,_,_⟩
      · rw [atPC] at here; cases here
        have hseg : seg = (agentProgramLocal (cfg.laneArgs oracle t)).segment sc.cursor := by
          rw [code]; simp [scanLanesLaunch, scanLaneProgram, ht, own]
        obtain ⟨r,w,_⟩ := agentProgramLocal_segment_run_of_noMem
          (args := cfg.laneArgs oracle t) (c := cfg.cta) rfl sc.noMem s.mem
        intro o ho q k m access
        rcases List.mem_append.mp ho with prior | now
        · exact old _ prior _ _ _ access
        obtain rfl := List.mem_singleton.mp now
        cases k <;> cases m <;> simp [hseg,Occurrence.access,r,w] at access
      · rw [atPC] at here; cases here
  | @fire a hd tl cont final vs atPC _ events =>
    obtain ⟨t,ht,rfl⟩ := StructInv.onlyScanPc (ExecInvAt.struct inv) a (by simp [atPC])
    have lane := ExecInvAt.laneOk inv t ht
    cases eq : phase t with
    | none => rw [eq] at lane; rw [lane.2] at atPC; cases atPC
    | some p =>
      rw [eq] at lane
      rcases lane.2 with ⟨_,here,_,_⟩ | ⟨g,next,ls,_,cut,_,here,_,_⟩
      · rw [atPC] at here; cases here
      · rw [atPC] at here; cases here
        cases events with
        | cons _ _ _ _ rest =>
          cases rest
          intro o ho q k m access
          rcases List.mem_append.mp ho with prior | now
          · exact old _ prior _ _ _ access
          obtain rfl := List.mem_singleton.mp now
          exact cut_access (fun i e => guarded t ht i (by rw [eq,e])) cut q k m access
  | deliver pending => rw [StructInv.noPending (ExecInvAt.struct inv)] at pending; simp at pending

theorem scan_accesses {init : DistState} {sc : Schedule}
    (hi : ScanInitState cfg x init) (fit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (oracleOK : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    (run : Run (scanLanesLaunch cfg oracle reach cells)
      ((scanLanesLaunch cfg oracle reach cells).initial init) sc u) :
    ∀ o ∈ u.history, ∀ q k m, o.access q k m → ScanAccess cfg q k := by
  have go : ∀ {a b cs}, Run (scanLanesLaunch cfg oracle reach cells) a cs b →
      ∀ ph, ExecInvAt cfg x oracle reach cells a ph →
        Guarded cfg ph → AllCovered cfg a.history → AllCovered cfg b.history := by
    intro a b cs path
    induction path with
    | nil => exact fun _ _ _ h => h
    | cons mv _ ih =>
      intro ph inv guard old
      obtain ⟨ph',inv',t,_,same,change⟩ := ExecInvAt.step fit oracleOK inv mv
      refine ih ph' inv' (next_guard inv' guard t (fun a h => (same a h).1) ?_)
        (covers_step inv guard old mv)
      rcases change with ⟨same',_⟩ | ⟨_,_,none,_⟩ | ⟨_,_,_,_,_,_,ready⟩
      · exact .inl same'
      · exact .inr (.inl none)
      · exact .inr (.inr ready)
  exact go run _ (ExecInvAt.init hi) (by intro _ _ _ e; cases e) (by intro _ h; cases h)

/-- This covers every prefix of every inner run from the cursor memory,
not just the schedule chosen to provide the copied result. -/
theorem footprint_covers (b : Shape) (P : Params) (r : Fin 2) (port : ScanPort P)
    {s : DistState} {sc : Schedule} (h : InRange P r s)
    (run : Run (lanes b P reach cells r s)
      ((lanes b P reach cells r s).initial (laneInput b P r s)) sc u) :
    let sg := ((wide (launch port b.threads b.two reach cells)).program (cta r 0)).segment 6
    ∀ o ∈ u.history, ∀ q k m, o.access q k m →
      (k = .load ∧ q ∈ sg.reads s) ∨ (k = .store ∧ q ∈ sg.writes s) := by
  have oracleOK := exactScanOracle_satisfies Bool.true P.nsplits b.warps b.positive (splits r s)
  have fit : Route.exclScan (splits r s) (config b P r).nsplits < 2 ^ 31 := by
    rw [count]; exact h
  have ready := mkScanInitState_valid (config b P r) (splits r s)
  have fp := scan_footprint (T := b.threads) (hT := b.two) (reach := reach) (w := cells) port r s
  intro sg o ho q k m access
  have ac := scan_accesses ready fit (by rw [count]; exact oracleOK) run o ho q k m access
  cases ac with
  | input j hj =>
    rw [count] at hj
    exact .inl ⟨rfl,fp.1.symm ▸ (show (config b P r).outsAddr j ∈ scanR P r ∪ reserve (cta r 0)
      from .inl ⟨j,hj,rfl⟩)⟩
  | output j hj =>
    rw [count] at hj
    exact .inr ⟨rfl,fp.2.symm ▸ (show (config b P r).locAddr j ∈ scanW P r ∪ reserve (cta r 0)
      from .inl ⟨j,hj,rfl⟩)⟩
  | readTmp j =>
    left; refine ⟨rfl,?_⟩; unfold sg; rw [fp.1]; exact .inr ⟨rfl,r.val,rfl,rfl⟩
  | writeTmp j =>
    right; refine ⟨rfl,?_⟩; unfold sg; rw [fp.2]; exact .inr ⟨rfl,r.val,rfl,rfl⟩

#axiomsClean scan_accesses
#axiomsClean footprint_covers
end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed

#stmtSurfaceSubset VeriTile.Bench.AllToAllVdev2DOffset.Composed.footprint_covers ⊆
  [VeriTile.Bench.AllToAllVdev2DOffset.Composed.InRange,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.ScanPort,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.Shape,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.Shape.threads,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.Shape.two,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.laneInput,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.lanes,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.launch,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.wide,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.Params,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.cta,
   VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes.ScanCursor,
   VeriTile.Dist.AccessKind,
   VeriTile.Dist.AccessKind.load,
   VeriTile.Dist.AccessKind.store,
   VeriTile.Dist.Addr,
   VeriTile.Dist.AgentProgram.segment,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Launch.program,
   VeriTile.Dist.Machine.history,
   VeriTile.Dist.Mode,
   VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.access,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.Segment,
   VeriTile.Dist.Segment.reads,
   VeriTile.Dist.Segment.writes,
   VeriTile.Dist.ShmemReach]
