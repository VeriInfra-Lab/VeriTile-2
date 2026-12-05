import bench.dist.tutorials.T03.Proofs.HostSignals
import bench.dist.tutorials.T02.Correct

namespace VeriTile.Tests.T03Publication
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T03 Publication

/-- PE0 contributes (-7,42). The peer initially holds different sentinels,
and full four-rank S7 inputs are initialized at all owner positions. -/
private def bytes (r : Fin 4) (i : Fin 2) : Byte :=
  if r = 0 then if i = 0 then 249 else 42 else ⟨r.val*2+i.val,by omega⟩

private noncomputable def initial : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p := match p.space with
    | .global r =>
      if p.region = "buf" then
        if h : r < 4 ∧ p.offset/2 = r then
          byteCell (bytes ⟨r,h.1⟩ ⟨p.offset%2,Nat.mod_lt _ (by decide)⟩)
        else .of .int (if p.offset = 0 then 5 else 6)
      else .of .nat 0
    | _ => .of .nat 0

private theorem admitted : Inputs bytes initial := by
  intro r i
  fin_cases r <;> fin_cases i <;> rfl

/-- Read the remote signed allgather values from the same config as the
successful K3 acquire. T02 supplies the concrete lawful physical cell writer. -/
theorem ordered :
    ∃ pre f, Run (launch Bool.true VeriTile.Bench.T02.RouteB.Example.writer)
      ((launch Bool.true VeriTile.Bench.T02.RouteB.Example.writer).initial initial) [.agent sender,.agent sender] pre ∧
      Run (launch Bool.true VeriTile.Bench.T02.RouteB.Example.writer) pre [.delivery 1,.agent receiver,.agent receiver] f ∧
      f.history.getLast? = some (.issued receiver poll) ∧
      (f.mem.cell (byteAt 1 0)).readAs .int = some (-7) ∧ (f.mem.cell (byteAt 1 1)).readAs .int = some 42 := by
  obtain ⟨p,f,r,_,t,h,_,a,b⟩ := ordered_publication VeriTile.Bench.T02.RouteB.Example.writer initial (by rfl)
  exact ⟨p,f,r,t,h,by rw [a]; rfl,by rw [b]; rfl⟩

theorem s7 :
    let l := launch Bool.true VeriTile.Bench.T02.RouteB.Example.writer
    ∃ pre f, Run l (l.initial initial) [.agent sender,.agent sender] pre ∧
      Run l pre [.delivery 1,.agent receiver,.agent receiver] f ∧
      f.history.getLast? = some (.issued receiver poll) ∧
      ∀ i : Fin 2, ((f.mem.cell (byteAt 1 i)).readAs .int).map (fun z => (z : ℝ)) =
        some (allGather (tensor bytes) 1 (finProdFinEquiv ((0 : Fin 4),i),())) :=
  first_chunk VeriTile.Bench.T02.RouteB.Example.writer initial bytes admitted (by rfl)

/-- The replacement lets the same receiver read flag 11 with 5 and 6 still
at its two byte addresses. The next signed delivery changes both to -7,42. -/
theorem unordered :
    ∃ mid after_, Run (launch Bool.false VeriTile.Bench.T02.RouteB.Example.writer)
      ((launch Bool.false VeriTile.Bench.T02.RouteB.Example.writer).initial initial)
      [.agent sender,.agent sender,.agent sender,.agent sender,.agent receiver,.agent receiver] mid ∧
      mid.trace.getLast? = some (receiver,poll.event) ∧
      (mid.mem.cell (signalAt 1 0)).readAs .nat = some 11 ∧
      (mid.mem.cell (byteAt 1 0)).readAs .int = some 5 ∧ (mid.mem.cell (byteAt 1 1)).readAs .int = some 6 ∧
      InFlight mid.trace (byteAt 1 0) ∧ step (launch Bool.false VeriTile.Bench.T02.RouteB.Example.writer) mid (.delivery 1) after_ ∧
      (after_.mem.cell (byteAt 1 0)).readAs .int = some (-7) ∧ (after_.mem.cell (byteAt 1 1)).readAs .int = some 42 := by
  obtain ⟨m,f,run,h,flag,a,b,flight,step_,u,v⟩ := unordered_publication VeriTile.Bench.T02.RouteB.Example.writer initial
  exact ⟨m,f,run,by rw [h]; rfl,by rw [flag]; rfl,by rw [a]; rfl,by rw [b]; rfl,
    flight,step_,by rw [u]; rfl,by rw [v]; rfl⟩

#axiomsClean ordered
#axiomsClean s7
#axiomsClean unordered
#print_trust_assumptions unordered

open VeriTile.Bench.T03.FirstHost

example : firstBank = 1 ∧ firstSignal = 11 := by decide

example : ∃ typed pre f, admit initialized initial = .ok typed ∧
    let l := launch Bool.true VeriTile.Bench.T02.RouteB.Example.writer
    Run l (l.initial typed) [.agent sender,.agent sender] pre ∧
    Run l pre [.delivery 1,.agent receiver,.agent receiver] f ∧
    f.history.getLast? = some (.issued receiver poll) ∧
    ∀ i : Fin 2, ((f.mem.cell (byteAt 1 i)).readAs .int).map (fun z => (z : ℝ)) =
      some (allGather (tensor bytes) 1 (finProdFinEquiv ((0 : Fin 4),i),())) :=
  first_chunk_from_host _ initial bytes rfl admitted

/-- Distinct inactive/active bank contents detect changing the first-round
selector. NVSHMEM reinterprets signed -1 as the maximum uint64. -/
example : ((FirstHost.admit (fun bank _ => List.replicate 4 (.of .int (if bank = 1 then -1 else 17)))
    initial).toOption.map fun s => (s.cell (signalAt 3 3)).readAs .nat) = some (some (2^64-1)) := by rfl

/-- A distinct value in every slot and rank detects transposition and an
accidental read from PE0's symmetric allocation. -/
example : ((FirstHost.admit (fun _ r => (List.range 4).map (fun k => .of .int (r.val * 4 + k : Nat)))
    initial).toOption.map fun s => (s.cell (signalAt 3 2)).readAs .nat) = some (some 14) := by rfl

example : admit (fun _ _ => [.of .int 0]) initial =
    .error "T03 signal: expected four words per rank" := by rfl

example : admit (fun _ _ => List.replicate 4 (.of .nat 0)) initial =
    .error "T03 signal: expected an int64 cell" := by rfl

example : admit initialized { initial with numRanks := 3 } =
    .error "T03 signal: expected four ranks" := by rfl

end VeriTile.Tests.T03Publication
