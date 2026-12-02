import bench.dist.tutorials.T01.Proofs.ConsumerOutput
import VeriTile.Dist.Frontend.SignalRegion
import VeriTile.Meta.StatementAudit

/-! Checked signed host initialization for the first T01 producer/consumer handoff.
The source launch has two ranks and 32 words per rank. -/

namespace VeriTile.Bench.T01.Fixed.HostSignals
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend

/-- Replace the listed projected words by the signed-zero storage the host allocated. -/
def backing (s : DistState) (words : List Addr) : DistState :=
  {s with cell := fun q => if q ∈ words then .of .int 0 else s.cell q}

/-- Import the source storage according to the fixed launch declaration. -/
def installWord (s : DistState) (p : Addr) : Except String DistState := do
  let some reading := (launchArgs .eq 2 0 0).signalRegion p
    | throw "T01 signal: undeclared allocation"
  reading.install "T01 signal" s p

def install (words : List Addr) (s : DistState) : Except String DistState :=
  words.foldlM installWord s

private theorem pop (s : DistState) (p : Addr) (tail : List Addr) (fresh : p ∉ tail)
    (declared : (launchArgs .eq 2 0 0).signalRegion p = some .int64)
    (zero : s.cell p = .of .nat 0) :
    installWord (backing s (p :: tail)) p =
      .ok (backing s tail) := by
  have h : (backing s (p :: tail)).cell p = .of .int 0 := by simp [backing]
  have decode : SignalRegion.Reading.int64.fromStorage "T01 signal" (.of .int 0) = .ok 0 := by rfl
  simp only [installWord,declared,SignalRegion.Reading.install,h,decode]
  change Except.ok ((backing s (p :: tail)).putCell p (.of .nat 0)) = Except.ok (backing s tail)
  congr 1
  change DistState.mk _ _ _ = DistState.mk _ _ _
  congr 1
  funext q
  by_cases eq : q = p
  · subst q; simp [backing,fresh,zero]
  · simp [backing,eq]

theorem admits (s : DistState) (words : List Addr) (unique : words.Nodup)
    (declared : ∀ p ∈ words, (launchArgs .eq 2 0 0).signalRegion p = some .int64)
    (zero : ∀ p ∈ words, s.cell p = .of .nat 0) :
    install words (backing s words) = .ok s := by
  induction words with
  | nil =>
    unfold install backing
    simp
    rfl
  | cons p tail ih =>
    obtain ⟨fresh,rest⟩ := List.nodup_cons.mp unique
    unfold install
    rw [List.foldlM_cons]
    rw [pop s p tail fresh (declared p (by simp)) (zero p (by simp))]
    exact ih rest (fun q h => declared q (by simp [h])) (fun q h => zero q (by simp [h]))

def hostWords : List Addr :=
  (List.range 2).flatMap (fun r => (List.range slots).map (fun k => ⟨.global r,"signal",k⟩))

private theorem uniqueWords : hostWords.Nodup := by decide
theorem wordCount : hostWords.length = 64 := by decide

open VeriTile.Dist.Frontend.TritonDist Execution ConsumerOutput
open private appendOne from bench.dist.tutorials.T01.Proofs.HandoffExecution

/-- Host payloads retain their physical FP32 tags. Only the allocated 32 signal
words on each of the two ranks start as signed zeros. -/
noncomputable def rawHost := backing typedFixture hostWords

theorem rawSignal (r : Fin 2) (k : Fin slots) :
    rawHost.cell ⟨.global r.val,"signal",k.val⟩ = .of .int 0 := by
  have address : (⟨.global r.val,"signal",k.val⟩ : Addr) ∈ hostWords :=
    List.mem_flatMap.mpr ⟨r.val,List.mem_range.mpr r.isLt,
      List.mem_map.mpr ⟨k.val,List.mem_range.mpr k.isLt,rfl⟩⟩
  simp [rawHost,backing,address]

theorem installsPhysicalWords : install hostWords rawHost = .ok typedFixture := by
  apply admits typedFixture hostWords uniqueWords
  all_goals
    intro p mem
    obtain ⟨r,_,keys⟩ := List.mem_flatMap.mp mem
    obtain ⟨k,_,rfl⟩ := List.mem_map.mp keys
    rfl

example : installWord rawHost ⟨.global 1,"queue",0⟩ =
    .error "T01 signal: undeclared allocation" := by rfl

example : let p : Addr := ⟨.global 1,"signal",0⟩
    installWord (rawHost.putCell p (.of .int (-1))) p =
      .error "T01 signal: signed flag outside counting range" := by rfl

/-- Both readings cross the fixed producer's threshold-zero wait from the
successfully admitted host allocation. -/
theorem sourceZero (reading : DL.WaitReading) :
    ∃ typed f, install hostWords rawHost = .ok typed ∧
      Run (hostLaunch reading physicalWriter) ((hostLaunch reading physicalWriter).initial (Output.algorithmState typed))
        [.agent producer0,.agent producer0] f ∧ f.trace = [(producer0,firstWait reading 1 0 0)] := by
  obtain ⟨f,run,trace,_⟩ := producer_first_wait_run reading physicalWriter
  exact ⟨typedFixture,f,installsPhysicalWords,run,trace⟩

/-- The fourteenth source choice fires the consumer EQ1 and returns its
published count from the same host-initialized two-rank launch. -/
theorem sourceOne :
    let l := hostLaunch .eq physicalWriter
    ∃ (typed : DistState) (p f : Config Cursor), install hostWords rawHost = .ok typed ∧
      Run l (l.initial (Output.algorithmState typed))
        (List.replicate 12 (.agent producer0) ++ [.agent consumer0]) p ∧
      Run l (l.initial (Output.algorithmState typed))
        (List.replicate 12 (.agent producer0) ++ [.agent consumer0,.agent consumer0]) f ∧
      Fire l p.toMachine ⟨consumer0,firstWait .eq 1 0 1,.noValue⟩ f.mem p.pending (some (.of .nat 1)) ∧
      step l p (.agent consumer0) f := by
  obtain ⟨p,f,_,_,_,park,_,stepOne,fire,run,_⟩ := ConsumerHandoff.physical_acquire physicalWriter rfl
  exact ⟨typedFixture,p,f,installsPhysicalWords,
    appendOne (HandoffExecution.release_run physicalWriter) park,run,fire,stepOne⟩

/-- After checked host initialization the fixed fifteen-choice EQ run passes
the consumer's threshold-one wait and changes all first-tile output words. -/
theorem sourceOutput :
    let l := hostLaunch .eq physicalWriter
    ∃ typed f, install hostWords rawHost = .ok typed ∧ Run l (l.initial (Output.algorithmState typed))
      (List.replicate 12 (.agent producer0) ++ List.replicate 3 (.agent consumer0)) f ∧
      ∀ k : Fin 128, Output.fp32At? (Output.algorithmState typed) ⟨.global 1,"output",k.val⟩ =
        some (.of .fp32 (some (0 : ℝ))) ∧
        Output.fp32At? f.mem ⟨.global 1,"output",k.val⟩ =
          some (typed.cell ⟨.global 0,"input",k.val⟩) ∧
        Output.fp32At? f.mem ⟨.global 1,"output",k.val⟩ = some (.of .fp32 (some (11 : ℝ))) := by
  obtain ⟨f,run,value⟩ := first_physical_output
  exact ⟨typedFixture,f,installsPhysicalWords,run,fun k => ⟨(value k).1,(value k).2.1,(value k).2.2.1⟩⟩

#axiomsClean rawSignal
#axiomsClean installsPhysicalWords
#axiomsClean sourceZero
#axiomsClean sourceOne
#axiomsClean sourceOutput
#print_trust_assumptions sourceOutput
#axiomsClean admits
end VeriTile.Bench.T01.Fixed.HostSignals
