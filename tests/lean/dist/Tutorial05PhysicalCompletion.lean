import bench.dist.tutorials.T05.Correct

namespace VeriTile.Tests.T05PhysicalCompletion
open VeriTile.Bench.T05 VeriTile.Bench.T05.BF16
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.FetchAddObservation (putCellWrites)

def integralValue (q : Fin 2) (_ : Fin (2*256) × Fin 64) : Rat :=
  if q.val = 0 then 1 else 2

private def integralWord (q : Fin 2) (coord : Fin (2*256) × Fin 64) : Word :=
  FP.round .bf16 .ieeeValue (integralValue q coord)

def integralState : CompiledWordState := {
  init := fun region offset => .mk .bf16 (some (FP.round .bf16 .ieeeValue
    (if region == "scatter" then if offset < 256*64 then 1 else 2 else 19)))
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => FP.Structural.defaultValue d }

private theorem integral_placed (r : Fin 2) : ScatterWords integralWord r integralState := by
  intro q u
  have hi := u.1.isLt
  have hj := u.2.isLt
  simp only [State.read,integralState,Std.HashMap.getD_empty]
  change some (FP.round .bf16 .ieeeValue (if (q.val * 256 + u.1.val) * 64 + u.2.val < 256*64
      then 1 else 2)) = some (FP.round .bf16 .ieeeValue (if q.val = 0 then 1 else 2))
  by_cases h : q.val = 0
  · rw [if_pos (show (q.val * 256 + u.1.val) * 64 + u.2.val < 256*64 by omega),if_pos h]
  · rw [if_neg (show ¬ (q.val * 256 + u.1.val) * 64 + u.2.val < 256*64 by omega),if_neg h]

private theorem integral_finite (q : Fin 2) (xy : Fin (2*256) × Fin 64) :
    (integralWord q xy).toRat? = some (integralValue q xy) := by fin_cases q <;> unfold integralWord integralValue <;> decide +kernel

private theorem integral_exact (r : Fin 2) (u : Coordinate 256 64) :
    ExactOrder ((senders r).map (fun q => integralValue q (finProdFinEquiv (r,u.1),u.2))) := by
  fin_cases r <;> constructor
  all_goals first | trivial | (intro z; cases z <;> unfold integralValue <;> decide +kernel)

noncomputable def integralHost : DistState := {
  numRanks := 2, context := (DistState.single default).context,
  cell := fun p => if p.region = "input" then match p.space with
    | .global 0 => finiteCell 1 | _ => finiteCell 2
    else if p.region = "scatter" then finiteCell 0 else MemCell.of .nat 0 }

private theorem integral_init : @Initial 2 256 64 (fun q xy => (integralValue q xy : ℝ)) integralHost := by
  refine ⟨?_,?_,?_⟩
  · intro q dst u
    fin_cases q
    · change some (((1 : ℝ) : WithBot ℝ)) = some ((((1 : Rat) : ℝ) : WithBot ℝ))
      norm_num
    · change some (((2 : ℝ) : WithBot ℝ)) = some ((((2 : Rat) : ℝ) : WithBot ℝ))
      norm_num
  · intro r peer; rfl
  · intro r stage; rfl

private def decodedPair (rank : Fin 2) : Option (Option Rat × Option Rat) := do
  let f ← interp (FPValue.partialAlgebra .bf16) (quotedK10 2 256 64 rank.val) integralState
  return (sourceOutputValue f ((0,0) : Coordinate 256 64),
    ((f.read "output" (256*64)).read .bf16).bind FP.Value.toRat?)

#guard decodedPair 0 == some (some 3,some 19)
#guard decodedPair 1 == some (some 3,some 19)

private theorem integral_spec (r : Fin 2) (u : Coordinate 256 64) :
    reduceScatter (fun dst _ => shapeOrder (senders dst))
      (fun q xy => (integralValue q xy : ℝ)) r u = 3 := by
  fin_cases r
  · change ((2 : Rat) : ℝ) + ((1 : Rat) : ℝ) = 3
    norm_num
  · change ((1 : Rat) : ℝ) + ((2 : Rat) : ℝ) = 3
    norm_num

open VeriTile.Tests.E2ReadsFromDetermined (filterA fullLog groupLog logUpTo)

private theorem actual_tile_wait {cs last}
    (run : Run (launch Bool.true 2 128 256 64 putCellWrites)
      ((launch Bool.true 2 128 256 64 putCellWrites).initial integralHost) cs last)
    (done_ : Complete last) (r : Fin 2) :
    let a := Stream.tile r 0
    Occurrence.issued a (take a (Stream.streamCounter r Bool.true) .gpu 128) ∈ last.history := by
  let b : Fin (tiles 256 64) := ⟨0,by decide⟩
  let a := Stream.tile r b
  let e := take a (Stream.streamCounter r Bool.true) .gpu 128
  let role : Role 2 128 256 64 := .tile r b
  have hist := completedRoleLog run done_ role
  have has : Occurrence.issued a e ∈ filterA role.owner (last.history.map erase) := by
    rw [hist]
    change _ ∈ fullLog a [(e,[])]
    simp [fullLog,logUpTo,groupLog]
  obtain ⟨o,occur,erased⟩ := List.mem_map.mp (List.mem_filter.mp has).1
  change Occurrence.issued a e ∈ last.history
  have orig : o = Occurrence.issued a e := by
    cases o <;> first | exact erased | cases erased
  exact orig ▸ occur

private theorem fixture_pid (u : Coordinate 256 64) : integralState.pids 0 = tileIndex u := by
  change 0 = u.1.val / 256 * _ + u.2.val / 64
  simp [Nat.div_eq_of_lt u.1.isLt,Nat.div_eq_of_lt u.2.isLt]

/-- Each of the two 256×64 CTAs consumes the source words 1 and 2. A common
completed 128-lane-per-rank launch starts from stale scatter memory, fires
both tiles' GE128 waits, and returns three in all 32,768 output cells. Each
real source CTA runs once, with its own physical state for every readback. -/
theorem aligned_two_senders :
    (∀ (r q : Fin 2) (u : Coordinate 256 64), integralValue q (finProdFinEquiv (r,u.1),u.2) ≠ 0) ∧
    (∀ (r : Fin 2) (u : Coordinate 256 64),
      ExactOrder ((senders r).map (fun q => integralValue q (finProdFinEquiv (r,u.1),u.2)))) ∧
    ∃ cs last, Run (launch Bool.true 2 128 256 64 putCellWrites)
        ((launch Bool.true 2 128 256 64 putCellWrites).initial integralHost) cs last ∧
      Complete last ∧ ¬ DataRace (launch Bool.true 2 128 256 64 putCellWrites) last.history ∧
      ∀ r : Fin 2,
        (let a := Stream.tile r 0
         Occurrence.issued a (take a (Stream.streamCounter r Bool.true) .gpu 128) ∈ last.history) ∧
        ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 2 256 64 r.val) integralState = some f ∧
          ∀ u : Coordinate 256 64,
            (sourceOutputValue f u).map (fun (q : Rat) => (q : ℝ)) = some 3 ∧
            last.mem.cell (outputSlot r u.1 u.2) = finiteCell 3 := by
  obtain ⟨verified,cs,last,rr,done_,drf⟩ := model_t05 integral_init (by decide : 2 ≤ 128) putCellWrites
  refine ⟨?_,integral_exact,cs,last,rr,done_,drf,?_⟩
  · intro r q u; fin_cases q <;> norm_num [integralValue]
  intro r
  have current (u : Coordinate 256 64) :=
    physical_tile_result r u (by decide) integralState (fixture_pid u) rfl integralWord integralValue
      (integral_placed r) (fun q => integral_finite q _) (integral_exact r u)
  obtain ⟨f,ran,_⟩ := current (0,0)
  refine ⟨actual_tile_wait rr done_ r,f,ran,?_⟩
  intro u
  obtain ⟨t,also,_,_,numeric⟩ := current u
  rw [ran] at also
  cases Option.some.inj also
  have output := verified.2 cs last rr done_ r u
  rw [integral_spec r u] at numeric output
  exact ⟨numeric,output⟩

/-- At the last word of rank one's 256×64 output, use the ordinary-invocation
entry point with each of its registered source assumptions explicit. -/
theorem registered_last_word (spin : Assumption.spin_wait_one_blocking_event)
    (peer : Assumption.p2p_native_atomic_supported) (stream : Assumption.t05_current_stream_order)
    (copy : Assumption.t05_host_scatter_copy)
    (ambient : RegionName → Nat → FP.Structural.Cell (Option Word)) :
    let u : Coordinate 256 64 := (255,63)
    let src := placedWordState integralWord (1 : Fin 2) (tileIndex u) (tiles 256 64) ambient
    ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 2 256 64 1) src = some f ∧
      (sourceOutputValue f u).map (fun q : Rat => (q : ℝ)) = some 3 ∧
      ∀ cs last, Run (launch Bool.true 2 128 256 64 putCellWrites)
        ((launch Bool.true 2 128 256 64 putCellWrites).initial integralHost) cs last → Complete last →
        (sourceOutputValue f u).map (fun q : Rat => finiteCell (q : ℝ)) =
          some (last.mem.cell (outputSlot (1 : Fin 2) u.1 u.2)) := by
  let u : Coordinate 256 64 := (255,63)
  have invocation : OrdinaryInvocation 2 128 256 64 putCellWrites _ :=
    .pinned spin peer stream copy
  obtain ⟨_,_,f,ran,_,numeric,agree⟩ := source_output_on_completion
    integralWord integralValue invocation integral_init (by decide) integral_finite integral_exact
    (by decide) (1 : Fin 2) u ambient
  rw [integral_spec 1 u] at numeric
  exact ⟨f,ran,numeric,agree⟩

#axiomsClean registered_last_word
#print_trust_assumptions registered_last_word

#axiomsClean aligned_two_senders
#print_trust_assumptions aligned_two_senders
namespace PartialTile

/-- The two tail rows start at global scatter rows 256 and 513.
The adjacent word at row 257 is a distinct sender's first row. -/
private def inputAt (first second spill off : Nat) : Nat :=
  let row := off / 64
  let col := off % 64
  if row = 256 then first + col % 2
  else if row = 513 then second + 2 * (col % 2)
  else if off = 257*64 then spill
  else 0

private def state (first second spill : Nat) : CompiledWordState := {
  init := fun region off => .mk .bf16 (some (FP.round .bf16 .ieeeValue
    (if region == "scatter" then (inputAt first second spill off : Rat) else 19)))
  pids := fun _ => 1
  numPids := fun _ => 2
  undef := fun d _ _ => FP.Structural.defaultValue d }

private def observeTail (first second spill : Nat) : Option (Option Rat × Option Rat) := do
  let f ← interp (FPValue.partialAlgebra .bf16) (quotedK10 2 257 64 0) (state first second spill)
  let output (off : Nat) := ((f.read "output" off).read .bf16).bind FP.Value.toRat?
  guard ((List.range 64).all fun col =>
    output (256*64+col) == some ((first + second + 3 * (col % 2) : Nat) : Rat))
  guard (output (256*64-1) == some 19 && output (257*64) == some 19)
  let accum ← f.getReg .bf16 [256,64] "accum"
  return ((accum (1,0,PUnit.unit)).bind FP.Value.toRat?, output (257*64-1))

-- Both physical senders affect the entire valid last row. Varying only the
-- cross-shard word changes the padded lane and preserves all 64 live outputs.
#guard observeTail 1 2 7 == some (some 7,some 6)
#guard observeTail 1 2 13 == some (some 13,some 6)
#guard observeTail 3 2 7 == some (some 7,some 8)
#guard observeTail 1 6 7 == some (some 7,some 10)

private def value (q : Fin 2) (xy : Fin (2*257) × Fin 64) : Rat :=
  if q.val = 0 then ((1 + xy.2.val % 2 : Nat) : Rat)
  else ((2 + 2 * (xy.2.val % 2) : Nat) : Rat)

private def word (q : Fin 2) (xy : Fin (2*257) × Fin 64) : Word :=
  FP.round .bf16 .ieeeValue (value q xy)

private abbrev last : Coordinate 257 64 := (256,63)

private theorem last_sum :
    reduceScatter (fun dst _ => shapeOrder (senders dst))
      (fun q xy => (value q xy : ℝ)) (0 : Fin 2) last = 6 := by
  change ((4 : Rat) : ℝ) + ((2 : Rat) : ℝ) = 6
  norm_num

/-- The source-level result for the physical last output of the 257-row shard,
with two nonzero contributions, 2 and 4. This same CTA may read across the
shard on padded lanes. The initial value of that extra word is arbitrary. -/
theorem last_word (spill : Nat) :
    ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 2 257 64 0) (state 1 2 spill) = some f ∧
      (sourceOutputValue f last).map (fun (x : Rat) => (x : ℝ)) = some 6 := by
  let r : Fin 2 := 0
  have placed (q : Fin 2) :
      ((state 1 2 spill).read "scatter" ((q.val*257+last.1.val)*64+last.2.val)).read .bf16 =
        some (word q (finProdFinEquiv (r,last.1),last.2)) := by
    fin_cases q <;> simp only [state,State.read,Std.HashMap.getD_empty] <;> rfl
  have finite (q : Fin 2) :
      (word q (finProdFinEquiv (r,last.1),last.2)).toRat? =
        some (value q (finProdFinEquiv (r,last.1),last.2)) := by
    fin_cases q <;> decide +kernel
  have exactSums : ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,last.1),last.2))) := by
    constructor
    · intro sign; cases sign <;> decide +kernel
    · trivial
  obtain ⟨f,ran,num⟩ := valid_output_s7 r last (state 1 2 spill)
    (by change 1 = tileIndex last; decide) (by rfl) word value placed finite exactSums
  refine ⟨f,ran,?_⟩
  rw [show r = (0 : Fin 2) from rfl, last_sum] at num
  exact num

#axiomsClean last_word
#print_trust_assumptions last_word

private theorem words_finite (q : Fin 2) (xy : Fin (2*257) × Fin 64) :
    (word q xy).toRat? = some (value q xy) := by
  have parity : xy.2.val % 2 = 0 ∨ xy.2.val % 2 = 1 := by omega
  rcases parity with h | h <;> fin_cases q <;> simp only [word,value,h] <;> decide +kernel

private theorem sums_exact (r : Fin 2) (u : Coordinate 257 64) :
    ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,u.1),u.2))) := by
  have parity : u.2.val % 2 = 0 ∨ u.2.val % 2 = 1 := by omega
  rcases parity with h | h <;> fin_cases r <;> constructor
  all_goals first | trivial | (intro z; cases z <;> simp only [value,h] <;> decide +kernel)

/-- The registered ordinary pilot and the separate interpreted CTA agree on
the last word of the same nonaligned shard, under the usual invocation and
initial-data premises. The source's additional reads have no pilot events. -/
theorem completed_last_word {w : CellWrites} {l : Launch Nat} {initialState : DistState}
    (inv : OrdinaryInvocation 2 128 257 64 w l)
    (init : Initial (fun q xy => (value q xy : ℝ)) initialState)
    (ambient : RegionName → Nat → FP.Structural.Cell (Option Word)) :
    Completes l initialState ∧
    ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 2 257 64 0)
      (placedWordState word (0 : Fin 2) (tileIndex last) (tiles 257 64) ambient) = some f ∧
      (sourceOutputValue f last).map (fun (x : Rat) => (x : ℝ)) = some 6 ∧
      ∀ cs final, Run l (l.initial initialState) cs final → Complete final →
        (sourceOutputValue f last).map (fun (x : Rat) => finiteCell (x : ℝ)) =
          some (final.mem.cell (outputSlot (0 : Fin 2) last.1 last.2)) := by
  obtain ⟨comp,_,f,ran,_,numeric,agree⟩ := valid_output_on_completion
    word value inv init (by decide) words_finite sums_exact (0 : Fin 2) last ambient
  rw [last_sum] at numeric
  exact ⟨comp,f,ran,numeric,agree⟩

#axiomsClean completed_last_word
#print_trust_assumptions completed_last_word

end PartialTile

end VeriTile.Tests.T05PhysicalCompletion
