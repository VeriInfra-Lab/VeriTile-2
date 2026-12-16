import bench.dist.tutorials.T01.Proofs.Symbolic.SourceCursor
import bench.dist.tutorials.T01.Proofs.WholeBridge
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! K1 site lowering. Each quoted call site is the same as in the fixed body.
The rank bound and the producer's successor in the lowered event now use N. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open private intBindings iterationBindings intReg natReg stepPrefixCode visitWork visitNodes visitNode visitSite visitIterations
  Advance Advance.more Advance.cut Prefix.run lowerSite lowerDL lowerShmem lowerExtra
  operandNat scalarAddress operandAddress operandValue scalarNat readOperand pointerAddr writeCode
  scalarResult copyResult pointerResult CallSite.operandType CallSite.checkedReading operandName
  SignalStorage.agrees reordered shmemEventWork
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private pSite1 pSite0 pSite2 pSite4 pSite3 pSite5
  pSite6 pSite7 pSite8 cSite9 cSite10 cSite11
  cSite12 cSite13 cSite14 pSite1A0 pSite1A1 pSite0A0
  pSite0A1 pSite0A2 pSite2A0 pSite2A1 pSite4A0 pSite4A1
  pSite3A0 pSite3A1 pSite8A0 pSite8A1 pSite8A2 cSite9A0
  cSite9A1 cSite9A2 cSite10A0 cSite10A1 cSite14A0 cSite14A1
  cSite14A2
  from bench.dist.tutorials.T01.Proofs.WholeBridge

variable {N : Nat}

/-! ## Section 3: Generic site lowering lemmas (parametric in item and state) -/

private theorem lower_dl_notify_gen (rd : DL.WaitReading) (r : Fin N) (pid peer off val : Nat)
    (hpeer : peer < N) (hval : val < 2^63) (pc : Cursor) (s : BlockState) (site : CallSite)
    (a0 a1 a2 : Lean.Syntax) (n0 n1 n2 : RegName)
    (hcall : site.call = .dl (.notify a0 a1 a2 .intraNode .set))
    (ht0 : CallSite.operandType site a0 = some ⟨n0, .ptr, []⟩)
    (ht1 : CallSite.operandType site a1 = some ⟨n1, .nat, []⟩)
    (ht2 : CallSite.operandType site a2 = some ⟨n2, .int, []⟩)
    (hstor : CallSite.checkedReading site (launchArgs rd N r pid).signalRegion ⟨.global peer, "signal", off⟩ = some (some .int64))
    (hr0 : s.regs .ptr [] n0 = some (Tile.scalar (("signal" : RegionName), off)))
    (hr1 : s.regs .nat [] n1 = some (Tile.scalar peer))
    (hr2 : s.regs .int [] n2 = some (Tile.scalar (val : Int))) :
    lowerSite (launchArgs rd N r pid) pc s site =
      some (pc, [Work.emit { head := .mk (.bump ⟨.word ⟨.global peer, "signal", off⟩, .set, val, .atomic .sys .release⟩) none }]) := by
  have hneg : ¬ ((val : Int) < 0) := Int.not_lt.mpr (Int.natCast_nonneg val)
  have haddr : ViewName.address (.cta ⟨r.val, [pid]⟩) "signal" off = ⟨.global r.val, "signal", off⟩ := rfl
  have hacc : AccessibleAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      (.cta ⟨r.val, [pid]⟩) ⟨.global r.val, "signal", off⟩ := ⟨trivial, Or.inl rfl⟩
  have hsymm : VeriTile.Dist.symmAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      ⟨.global r.val, "signal", off⟩ peer = some ⟨.global peer, "signal", off⟩ := by
    simp [VeriTile.Dist.symmAt]
  have hnot : DL.notify (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      ⟨.global r.val, "signal", off⟩ peer val .intraNode .set =
      some (.bump ⟨.word ⟨.global peer, "signal", off⟩, .set, val, .atomic .sys .release⟩) := by
    simp [DL.notify, hsymm]
  have hstor' : CallSite.checkedReading site
      (fun p => if (p.region == { name := "signal" }) = Bool.true then some .int64 else none)
      ⟨.global peer, "signal", off⟩ = some (some .int64) := by
    simpa [launchArgs] using hstor
  simp only [lowerSite, hcall, lowerDL, DL.Call.lower, scalarAddress, operandAddress, operandValue, operandNat,
    readOperand, pointerAddr, scalarNat,
    ht0, ht1, ht2, hr0, hr1, hr2, Tile.scalar, TileShape.allIndices,
    List.head?, List.isEmpty, Option.bind_some, Option.map_some, MemCell.of, MemCell.readAs,
    dite_true, cast_eq, haddr, hneg, ite_false, Int.toNat_natCast, launchArgs, hpeer, guard, ite_true, hacc,
    hsymm, hnot, hstor', Option.join, id_eq, discard, Functor.mapConst, Function.comp_apply,
    VeriTile.Dist.Frontend.SignalRegion.typedOperand,
    VeriTile.Dist.Frontend.SignalRegion.Reading.limit, hval, bind, pure]
  rfl

private theorem lower_dl_wait_gen (rd : DL.WaitReading) (r : Fin N) (pid : Nat)
    (regName : RegionName) (dst : Fin N) (off val : Nat) (hval : val < 2^63)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (a0 a1 a2 : Lean.Syntax) (n0 n1 n2 destName : RegName)
    (hcall : site.call = .dl (.wait a0 a1 a2 .sys .acquire))
    (hdest : site.dest = some ⟨destName, .nat, []⟩)
    (ht0 : CallSite.operandType site a0 = some ⟨n0, .ptr, []⟩)
    (ht1 : CallSite.operandType site a1 = some ⟨n1, .nat, []⟩)
    (ht2 : CallSite.operandType site a2 = some ⟨n2, .int, []⟩)
    (haddr : ViewName.address (.cta ⟨r.val, [pid]⟩) regName off = ⟨.global dst.val, "signal", off⟩)
    (hstor : CallSite.checkedReading site (launchArgs rd N r pid).signalRegion ⟨.global dst.val, "signal", off⟩ = some (some .int64))
    (hr0 : s.regs .ptr [] n0 = some (Tile.scalar (regName, off)))
    (hr1 : s.regs .nat [] n1 = some (Tile.scalar (1 : Nat)))
    (hr2 : s.regs .int [] n2 = some (Tile.scalar (val : Int))) :
    lowerSite (launchArgs rd N r pid) pc s site =
      some (pc, [Work.emit { head := .mk (firstWait rd dst off val) none },
                 .finishWait site.id,
                 .code [.code [.assign .nat [] destName (.constNat site.id)]]]) := by
  have hneg : ¬ ((val : Int) < 0) := Int.not_lt.mpr (Int.natCast_nonneg val)
  have hacc : AccessibleAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      (.cta ⟨r.val, [pid]⟩) ⟨.global dst.val, "signal", off⟩ := ⟨trivial, Or.inr (by simp)⟩
  have hstor' : CallSite.checkedReading site
      (fun p => if (p.region == { name := "signal" }) = Bool.true then some .int64 else none)
      ⟨.global dst.val, "signal", off⟩ = some (some .int64) := by
    simpa [launchArgs] using hstor
  simp only [lowerSite, hcall, lowerDL, DL.Call.lower, scalarAddress, operandAddress, operandValue, operandNat,
    readOperand, pointerAddr, scalarNat,
    ht0, ht1, ht2, hr0, hr1, hr2, Tile.scalar, TileShape.allIndices,
    List.head?, List.isEmpty, Option.bind_some, Option.map_some, MemCell.of, MemCell.readAs,
    dite_true, cast_eq, haddr, hneg, ite_false, Int.toNat_natCast, launchArgs, guard, ite_true, hacc,
    hstor', Option.join, id_eq, discard, Functor.mapConst, Function.comp_apply,
    VeriTile.Dist.Frontend.SignalRegion.typedOperand,
    VeriTile.Dist.Frontend.SignalRegion.Reading.limit, hval,
    List.range_one, List.all_cons, List.all_nil, Nat.add_zero, Option.isSome_some,
    Bool.and_true, scalarResult, hdest, reordered, List.finRange_succ, List.finRange_zero,
    Equiv.refl_apply, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
    writeCode, DL.Wait.event, firstWait, waitCmp, bind, pure]
  cases rd <;> rfl

private theorem lower_dl_symmAt_gen (rd : DL.WaitReading) (r : Fin N) (pid peer : Nat)
    (reg : RegionName) (hsym : reg = "signal" ∨ reg = "queue") (hpeer : peer < N)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (a0 a1 : Lean.Syntax) (n0 n1 destName : RegName)
    (hcall : site.call = .dl (.symmAt a0 a1))
    (hdest : site.dest = some ⟨destName, .ptr, []⟩)
    (ht0 : CallSite.operandType site a0 = some ⟨n0, .ptr, []⟩)
    (ht1 : CallSite.operandType site a1 = some ⟨n1, .nat, []⟩)
    (hr0 : s.regs .ptr [] n0 = some (Tile.scalar (reg, (0 : Nat))))
    (hr1 : s.regs .nat [] n1 = some (Tile.scalar peer)) :
    let remoteName := ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global peer) reg
    lowerSite (launchArgs rd N r pid) pc s site =
      some (pc, [.code [.code [.assign .ptr [] destName (.ptrAdd .nil (.ptrBase remoteName) (.constNat 0))]]]) := by
  have haddr : ViewName.address (.cta ⟨r.val, [pid]⟩) reg 0 = ⟨.global r.val, reg, 0⟩ := by
    rcases hsym with rfl | rfl <;> rfl
  have hacc : AccessibleAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      (.cta ⟨r.val, [pid]⟩) ⟨.global r.val, reg, 0⟩ := ⟨trivial, Or.inl rfl⟩
  have haccPeer : AccessibleAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      (.cta ⟨r.val, [pid]⟩) ⟨.global peer, reg, 0⟩ := by
    rcases hsym with rfl | rfl <;> exact ⟨trivial, Or.inr (by simp)⟩
  have hsymm : VeriTile.Dist.symmAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      ⟨.global r.val, reg, 0⟩ peer = some ⟨.global peer, reg, 0⟩ := by
    rcases hsym with rfl | rfl <;> simp [VeriTile.Dist.symmAt]
  simp only [lowerSite, hcall, lowerDL, DL.Call.lower, scalarAddress, operandAddress, operandValue, operandNat,
    readOperand, pointerAddr, scalarNat,
    ht0, ht1, hr0, hr1, Tile.scalar, TileShape.allIndices,
    List.head?, List.isEmpty, Option.bind_some, MemCell.of, MemCell.readAs,
    dite_true, cast_eq, haddr, launchArgs, hpeer, guard, ite_true, hacc, haccPeer, hsymm,
    pointerResult, hdest, writeCode, bind, pure]
  rfl

private theorem lower_dl_consumeToken_gen (rd : DL.WaitReading) (r : Fin N) (pid wid : Nat)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (a0 a1 : Lean.Syntax) (n0 destName : RegName)
    (hcall : site.call = .dl (.consumeToken a0 a1))
    (hws : site.waitSource = some wid)
    (hin : wid ∈ pc.waits)
    (hdest : site.dest = some ⟨destName, .ptr, []⟩)
    (ht0 : CallSite.operandType site a0 = some ⟨n0, .ptr, []⟩) :
    lowerSite (launchArgs rd N r pid) pc s site =
      some (pc, [.code [.code [.assign .ptr [] destName (.ref .ptr [] n0)]]]) := by
  have hcont : pc.waits.contains wid = Bool.true := by simp [hin]
  simp only [lowerSite, hcall, lowerDL, DL.Call.lower, Option.bind_some, hws, Option.any_some, hcont,
    guard, ite_true, copyResult, hdest, ht0, writeCode, bind, pure]
  rfl

private theorem lower_barrier_gen (rd : DL.WaitReading) (r : Fin N) (pid : Nat)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (hcall : site.call = .extra .barrier) :
    let c : Cta := ⟨r.val, [pid]⟩
    lowerSite (launchArgs rd N r pid) pc s site =
      some ({ pc with ctaPhase := pc.ctaPhase + 1 },
        [Work.emit { head := .mk (.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩) none },
         Work.emit { head := .mk (.wait (.phase c 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire)) none }]) := by
  simp only [lowerSite, hcall, lowerExtra, launchArgs, guard, ite_true, Option.bind_some, bind, pure,
    LanguageExtra.Barrier.events, List.map_cons, List.map_nil, Nat.mul_one]
  rfl

private theorem lower_shmem_fence_gen (rd : DL.WaitReading) (r : Fin N) (pid : Nat)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (hcall : site.call = .shmem .fence) (hdest : site.dest = none) :
    lowerSite (launchArgs rd N r pid) pc s site =
      some (pc, [Work.emit { head := .mk (.fence (.shmem .release)) none }]) := by
  simp only [lowerSite, hcall, lowerShmem, Shmem.Call.lower, Option.bind_some, shmemEventWork,
    hdest, bind, pure]
  rfl

private theorem lower_sys_fence_gen (rd : DL.WaitReading) (r : Fin N) (pid : Nat)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (hcall : site.call = .extra .membar) :
    lowerSite (launchArgs rd N r pid) pc s site =
      some (pc, [Work.emit { head := .mk (.fence .plain) none }]) := by
  simp only [lowerSite, hcall, lowerExtra, LanguageExtra.Call.lower, bind, pure]
  rfl

/-! ## Section 4: Concrete T01 site-lowering instances and canonical cursors -/

theorem lower_pSite1 (rd : DL.WaitReading) (r : Fin N) (pid : Nat)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site1_arg0" = some (Tile.scalar (("signal" : RegionName), (0 : Nat))))
    (hr1 : s.regs .nat [] "__triton_dist_site1_arg1" = some (Tile.scalar ((r.val + 1) % N))) :
    let remoteName := ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global ((r.val + 1) % N)) "signal"
    lowerSite (launchArgs rd N r pid) pc s pSite1 =
      some (pc, [.code [.code [.assign .ptr [] "__triton_dist_site1_result"
        (.ptrAdd .nil (.ptrBase remoteName) (.constNat 0))]]]) := by
  apply lower_dl_symmAt_gen rd r pid ((r.val + 1) % N) "signal" (Or.inl rfl) (Nat.mod_lt _ (Nat.zero_lt_of_lt r.isLt))
    pc s pSite1 pSite1A0 pSite1A1 "__triton_dist_site1_arg0" "__triton_dist_site1_arg1"
    "__triton_dist_site1_result" (by rfl') (by rfl') (by rfl') (by rfl') hr0 hr1

theorem lower_pSite0 (rd : DL.WaitReading) (r : Fin N) (pid off val : Nat) (hval : val < 2^63)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site0_arg0" =
      some (Tile.scalar (ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global ((r.val + 1) % N)) "signal", off)))
    (hr1 : s.regs .nat [] "__triton_dist_site0_arg1" = some (Tile.scalar (1 : Nat)))
    (hr2 : s.regs .int [] "__triton_dist_site0_arg2" = some (Tile.scalar (val : Int))) :
    let dst : Fin N := ⟨(r.val + 1) % N, Nat.mod_lt _ (Nat.zero_lt_of_lt r.isLt)⟩
    lowerSite (launchArgs rd N r pid) pc s pSite0 =
      some (pc, [Work.emit { head := .mk (firstWait rd dst off val) none },
                 .finishWait 0,
                 .code [.code [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)]]]) := by
  let dst : Fin N := ⟨(r.val + 1) % N, Nat.mod_lt _ (Nat.zero_lt_of_lt r.isLt)⟩
  have haddr : ViewName.address (.cta ⟨r.val, [pid]⟩)
      (ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global dst.val) "signal") off =
      ⟨.global dst.val, "signal", off⟩ :=
    ViewName.address_name (.cta ⟨r.val, [pid]⟩) ⟨.global dst.val, "signal", off⟩
      (ViewName.visible_global _ _ _ _)
  have hstor : CallSite.checkedReading pSite0 (launchArgs rd N r pid).signalRegion
      ⟨.global dst.val, "signal", off⟩ = some (some .int64) := by
    rfl'
  exact lower_dl_wait_gen rd r pid _ dst off val hval pc s pSite0 pSite0A0 pSite0A1 pSite0A2
    "__triton_dist_site0_arg0" "__triton_dist_site0_arg1" "__triton_dist_site0_arg2"
    "__triton_dist_site0_result" (by rfl') (by rfl') (by rfl') (by rfl') (by rfl') haddr hstor hr0 hr1 hr2

theorem lower_pSite2 (rd : DL.WaitReading) (r : Fin N) (pid : Nat)
    (pc : Cursor) (s : BlockState) (hin : 0 ∈ pc.waits) :
    lowerSite (launchArgs rd N r pid) pc s pSite2 =
      some (pc, [.code [.code [.assign .ptr [] "__triton_dist_site2_result"
        (.ref .ptr [] "__triton_dist_site2_arg0")]]]) :=
  lower_dl_consumeToken_gen rd r pid 0 pc s pSite2 pSite2A0 pSite2A1
    "__triton_dist_site2_arg0" "__triton_dist_site2_result" (by rfl') (by rfl') hin (by rfl') (by rfl')

theorem lower_pSite4 (rd : DL.WaitReading) (r : Fin N) (pid : Nat)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site4_arg0" = some (Tile.scalar (("queue" : RegionName), (0 : Nat))))
    (hr1 : s.regs .nat [] "__triton_dist_site4_arg1" = some (Tile.scalar ((r.val + 1) % N))) :
    let remoteName := ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global ((r.val + 1) % N)) "queue"
    lowerSite (launchArgs rd N r pid) pc s pSite4 =
      some (pc, [.code [.code [.assign .ptr [] "__triton_dist_site4_result"
        (.ptrAdd .nil (.ptrBase remoteName) (.constNat 0))]]]) :=
  lower_dl_symmAt_gen rd r pid ((r.val + 1) % N) "queue" (Or.inr rfl) (Nat.mod_lt _ (Nat.zero_lt_of_lt r.isLt))
    pc s pSite4 pSite4A0 pSite4A1 "__triton_dist_site4_arg0" "__triton_dist_site4_arg1"
    "__triton_dist_site4_result" (by rfl') (by rfl') (by rfl') (by rfl') hr0 hr1

theorem lower_pSite3 (rd : DL.WaitReading) (r : Fin N) (pid : Nat)
    (pc : Cursor) (s : BlockState) (hin : 0 ∈ pc.waits) :
    lowerSite (launchArgs rd N r pid) pc s pSite3 =
      some (pc, [.code [.code [.assign .ptr [] "__triton_dist_site3_result"
        (.ref .ptr [] "__triton_dist_site3_arg0")]]]) :=
  lower_dl_consumeToken_gen rd r pid 0 pc s pSite3 pSite3A0 pSite3A1
    "__triton_dist_site3_arg0" "__triton_dist_site3_result" (by rfl') (by rfl') hin (by rfl') (by rfl')

theorem lower_pSite5 (rd : DL.WaitReading) (r : Fin N) (pid : Nat) (pc : Cursor) (s : BlockState) :
    let c : Cta := ⟨r.val, [pid]⟩
    lowerSite (launchArgs rd N r pid) pc s pSite5 =
      some ({ pc with ctaPhase := pc.ctaPhase + 1 },
        [Work.emit { head := .mk (.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩) none },
         Work.emit { head := .mk (.wait (.phase c 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire)) none }]) :=
  lower_barrier_gen rd r pid pc s pSite5 (by rfl')

theorem lower_pSite6 (rd : DL.WaitReading) (r : Fin N) (pid : Nat) (pc : Cursor) (s : BlockState) :
    lowerSite (launchArgs rd N r pid) pc s pSite6 =
      some (pc, [Work.emit { head := .mk (.fence (.shmem .release)) none }]) :=
  lower_shmem_fence_gen rd r pid pc s pSite6 (by rfl') (by rfl')

theorem lower_pSite7 (rd : DL.WaitReading) (r : Fin N) (pid : Nat) (pc : Cursor) (s : BlockState) :
    lowerSite (launchArgs rd N r pid) pc s pSite7 =
      some (pc, [Work.emit { head := .mk (.fence .plain) none }]) :=
  lower_sys_fence_gen rd r pid pc s pSite7 (by rfl')

theorem lower_pSite8 (rd : DL.WaitReading) (r : Fin N) (pid off val : Nat) (hval : val < 2^63)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site8_arg0" = some (Tile.scalar (("signal" : RegionName), off)))
    (hr1 : s.regs .nat [] "__triton_dist_site8_arg1" = some (Tile.scalar ((r.val + 1) % N)))
    (hr2 : s.regs .int [] "__triton_dist_site8_arg2" = some (Tile.scalar (val : Int))) :
    lowerSite (launchArgs rd N r pid) pc s pSite8 =
      some (pc, [Work.emit { head := .mk (.bump ⟨.word ⟨.global ((r.val + 1) % N), "signal", off⟩, .set, val, .atomic .sys .release⟩) none }]) := by
  have hstor : CallSite.checkedReading pSite8 (launchArgs rd N r pid).signalRegion
      ⟨.global ((r.val + 1) % N), "signal", off⟩ = some (some .int64) := by
    rfl'
  exact lower_dl_notify_gen rd r pid ((r.val + 1) % N) off val (Nat.mod_lt _ (Nat.zero_lt_of_lt r.isLt)) hval
    pc s pSite8 pSite8A0 pSite8A1 pSite8A2
    "__triton_dist_site8_arg0" "__triton_dist_site8_arg1" "__triton_dist_site8_arg2"
    (by rfl') (by rfl') (by rfl') (by rfl') hstor hr0 hr1 hr2

-- Consumer site instances
theorem lower_cSite9 (rd : DL.WaitReading) (r : Fin N) (pid off val : Nat) (hval : val < 2^63)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site9_arg0" = some (Tile.scalar (("signal" : RegionName), off)))
    (hr1 : s.regs .nat [] "__triton_dist_site9_arg1" = some (Tile.scalar (1 : Nat)))
    (hr2 : s.regs .int [] "__triton_dist_site9_arg2" = some (Tile.scalar (val : Int))) :
    lowerSite (launchArgs rd N r pid) pc s cSite9 =
      some (pc, [Work.emit { head := .mk (firstWait rd r off val) none },
                 .finishWait 9,
                 .code [.code [.assign .nat [] "__triton_dist_site9_result" (.constNat 9)]]]) := by
  have haddr : ViewName.address (.cta ⟨r.val, [pid]⟩) "signal" off = ⟨.global r.val, "signal", off⟩ := rfl
  have hstor : CallSite.checkedReading cSite9 (launchArgs rd N r pid).signalRegion
      ⟨.global r.val, "signal", off⟩ = some (some .int64) := by
    rfl'
  exact lower_dl_wait_gen rd r pid "signal" r off val hval pc s cSite9 cSite9A0 cSite9A1 cSite9A2
    "__triton_dist_site9_arg0" "__triton_dist_site9_arg1" "__triton_dist_site9_arg2"
    "__triton_dist_site9_result" (by rfl') (by rfl') (by rfl') (by rfl') (by rfl') haddr hstor hr0 hr1 hr2

theorem lower_cSite10 (rd : DL.WaitReading) (r : Fin N) (pid : Nat)
    (pc : Cursor) (s : BlockState) (hin : 9 ∈ pc.waits) :
    lowerSite (launchArgs rd N r pid) pc s cSite10 =
      some (pc, [.code [.code [.assign .ptr [] "__triton_dist_site10_result"
        (.ref .ptr [] "__triton_dist_site10_arg0")]]]) :=
  lower_dl_consumeToken_gen rd r pid 9 pc s cSite10 cSite10A0 cSite10A1
    "__triton_dist_site10_arg0" "__triton_dist_site10_result" (by rfl') (by rfl') hin (by rfl') (by rfl')

theorem lower_cSite11 (rd : DL.WaitReading) (r : Fin N) (pid : Nat) (pc : Cursor) (s : BlockState) :
    let c : Cta := ⟨r.val, [pid]⟩
    lowerSite (launchArgs rd N r pid) pc s cSite11 =
      some ({ pc with ctaPhase := pc.ctaPhase + 1 },
        [Work.emit { head := .mk (.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩) none },
         Work.emit { head := .mk (.wait (.phase c 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire)) none }]) :=
  lower_barrier_gen rd r pid pc s cSite11 (by rfl')

theorem lower_cSite12 (rd : DL.WaitReading) (r : Fin N) (pid : Nat) (pc : Cursor) (s : BlockState) :
    lowerSite (launchArgs rd N r pid) pc s cSite12 =
      some (pc, [Work.emit { head := .mk (.fence (.shmem .release)) none }]) :=
  lower_shmem_fence_gen rd r pid pc s cSite12 (by rfl') (by rfl')

theorem lower_cSite13 (rd : DL.WaitReading) (r : Fin N) (pid : Nat) (pc : Cursor) (s : BlockState) :
    lowerSite (launchArgs rd N r pid) pc s cSite13 =
      some (pc, [Work.emit { head := .mk (.fence .plain) none }]) :=
  lower_sys_fence_gen rd r pid pc s cSite13 (by rfl')

theorem lower_cSite14 (rd : DL.WaitReading) (r : Fin N) (pid off val : Nat) (hval : val < 2^63)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site14_arg0" = some (Tile.scalar (("signal" : RegionName), off)))
    (hr1 : s.regs .nat [] "__triton_dist_site14_arg1" = some (Tile.scalar r.val))
    (hr2 : s.regs .int [] "__triton_dist_site14_arg2" = some (Tile.scalar (val : Int))) :
    lowerSite (launchArgs rd N r pid) pc s cSite14 =
      some (pc, [Work.emit { head := .mk (.bump ⟨.word ⟨.global r.val, "signal", off⟩, .set, val, .atomic .sys .release⟩) none }]) := by
  have hstor : CallSite.checkedReading cSite14 (launchArgs rd N r pid).signalRegion
      ⟨.global r.val, "signal", off⟩ = some (some .int64) := by
    rfl'
  exact lower_dl_notify_gen rd r pid r.val off val r.isLt hval
    pc s cSite14 cSite14A0 cSite14A1 cSite14A2
    "__triton_dist_site14_arg0" "__triton_dist_site14_arg1" "__triton_dist_site14_arg2"
    (by rfl') (by rfl') (by rfl') (by rfl') hstor hr0 hr1 hr2

#axiomsClean lower_dl_notify_gen
#print_trust_assumptions lower_dl_notify_gen
#axiomsClean lower_dl_wait_gen
#print_trust_assumptions lower_dl_wait_gen
#axiomsClean lower_dl_symmAt_gen
#print_trust_assumptions lower_dl_symmAt_gen
#axiomsClean lower_dl_consumeToken_gen
#print_trust_assumptions lower_dl_consumeToken_gen
#axiomsClean lower_barrier_gen
#print_trust_assumptions lower_barrier_gen
#axiomsClean lower_shmem_fence_gen
#print_trust_assumptions lower_shmem_fence_gen
#axiomsClean lower_sys_fence_gen
#print_trust_assumptions lower_sys_fence_gen
#axiomsClean lower_pSite1
#print_trust_assumptions lower_pSite1
#axiomsClean lower_pSite0
#print_trust_assumptions lower_pSite0
#axiomsClean lower_pSite2
#print_trust_assumptions lower_pSite2
#axiomsClean lower_pSite4
#print_trust_assumptions lower_pSite4
#axiomsClean lower_pSite3
#print_trust_assumptions lower_pSite3
#axiomsClean lower_pSite5
#print_trust_assumptions lower_pSite5
#axiomsClean lower_pSite6
#print_trust_assumptions lower_pSite6
#axiomsClean lower_pSite7
#print_trust_assumptions lower_pSite7
#axiomsClean lower_pSite8
#print_trust_assumptions lower_pSite8
#axiomsClean lower_cSite9
#print_trust_assumptions lower_cSite9
#axiomsClean lower_cSite10
#print_trust_assumptions lower_cSite10
#axiomsClean lower_cSite11
#print_trust_assumptions lower_cSite11
#axiomsClean lower_cSite12
#print_trust_assumptions lower_cSite12
#axiomsClean lower_cSite13
#print_trust_assumptions lower_cSite13
#axiomsClean lower_cSite14
#print_trust_assumptions lower_cSite14

end VeriTile.Bench.T01.Symbolic
