/- Interpreter and S4 schedule-explorer harness for `tutorials-repaired-001` (#1921 / #279).

Reuses the VeriTile sequential interpreter (`VeriTile.Interp`) and distributed S4
explorer (`VeriTile.Dist.Explore`) drivers from `tests.lean.dist.Tutorial0408InterpCompare`
on the 6 repaired T04/T08 cases of `tutorials-repaired-001`:
- `t04/fixed/{normal,boundary}`: repaired T04 K6 (`04-deepseek-infer-all2all-fixed.py`,
  modeled by `T04PhaseParams.launch` with `withQuiet = true`, definitionally equal to
  `GridCompleted.Params.launch`) + verbatim K7 (`t04K7.mirror`).
- `t08/mesh_fixed/{normal,boundary}`: repaired T08 K19 `acq_rel` producer
  (`08-overlapping-gemm-reduce-scatter-fixed.py`) + repaired full-mesh handoff
  (`reduce_scatter_mesh_fixed.py`, modeled by `t08HandoffLaunch` mirroring `CombinedHandoff`)
  + K19 `ProducerMath.sourceMath` + verbatim K21 (`t08K21.mirror`).
- `t08/ring_repaired/{normal,boundary}`: repaired T08 K19 `acq_rel` producer paired with
  `bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py` (our own newly written
  single-CTA fused ring, not the upstream form), combining K19 `ProducerMath.sourceMath`,
  verbatim K21 (`t08K21.mirror`), the 4-actor K19 `acq_rel` handoff (`t08HandoffLaunch`),
  and a 2-rank single-CTA fused ring S4 launch (`t08Ring2Launch`) directly exercising
  `dl.wait` (GPU acquire), `putmem_signal_nbi_block` (SHMEM release), `signal_wait_until`
  (SHMEM acquire), and stage-1 BF16 reduction. -/
import Lean.Data.Json
import tests.lean.dist.Tutorial0408InterpCompare

namespace VeriTile.Tests.TutorialsRepaired001InterpCompare
open VeriTile VeriTile.Triton VeriTile.Triton.FP
open VeriTile.Interp VeriTile.Interp.Run VeriTile.Interp.Binary64
open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Tests.Tutorial0408InterpCompare

/-! ## 1. Two-rank single-CTA fused ring S4 launch (`ring_reduce_scatter_repaired.py`) -/

/-- Program counter for the computable 2-rank single-CTA fused ring S4 launch
mirroring `bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py`
(our own newly written single-CTA fused ring, not the upstream form) at `num_ranks = 2`. -/
inductive T08Ring2PC where
  | prodStore (r s : Bool)
  | stage0WaitIn (r : Bool)
  | stage0Put (r : Bool)
  | stage1WaitIn (r : Bool)
  | stage1WaitRed (r : Bool)
  | stage1Add (r : Bool)
  | stop
  deriving DecidableEq

private def boolNat (b : Bool) : Nat := if b then 1 else 0

def ring2Prod (r s : Bool) : Agent := .cta ⟨boolNat r, [10 + boolNat s]⟩
def ring2Cta (r : Bool) : Agent := .cta ⟨boolNat r, [0]⟩

def ring2InAddr (r s : Bool) : Addr := ⟨.global (boolNat r), "in", boolNat s⟩
def ring2InFlagAddr (r s : Bool) : Addr := ⟨.global (boolNat r), "in_flag", boolNat s⟩
def ring2RedAddr (r s : Bool) : Addr := ⟨.global (boolNat r), "red", boolNat s⟩
def ring2RedFlagAddr (r s : Bool) : Addr := ⟨.global (boolNat r), "red_flag", boolNat s⟩
def ring2OutAddr (r : Bool) : Addr := ⟨.global (boolNat r), "out", 0⟩
def ring2ObsLhsAddr (r : Bool) : Addr := ⟨.global (boolNat r), "obs_lhs", 0⟩
def ring2ObsRhsAddr (r : Bool) : Addr := ⟨.global (boolNat r), "obs_rhs", 0⟩

def ring2Symm (reg : RegionName) : Bool :=
  reg == "red" || reg == "red_flag"

/-- Representative K19 partial BF16 bit value for rank `r` and segment `s`. -/
structure Ring2Partials where
  p00 : Nat
  p01 : Nat
  p10 : Nat
  p11 : Nat

def Ring2Partials.get (vals : Ring2Partials) (r s : Bool) : Nat :=
  match r, s with
  | Bool.false, Bool.false => vals.p00
  | Bool.false, Bool.true => vals.p01
  | Bool.true, Bool.false => vals.p10
  | Bool.true, Bool.true => vals.p11

def ring2ProdSeg (r s : Bool) (val : Nat) : Segment where
  agent := ring2Prod r s
  run σ := some (σ.putCell (ring2InAddr r s) (.of .nat val))
  reads _ := ∅
  writes _ := {ring2InAddr r s}

/-- Stage-1 compute cut of `ring_reduce_scatter_fused_kernel` at `num_ranks = 2`:
reads local `in[r, r]` (`lhs`) and peer-delivered `red[r, r]` (`rhs`), records both
observed operands, and stores the BF16 sum `encodeBF16 (decodeBF16 lhs + decodeBF16 rhs)`
into `out[r]`. -/
def ring2AddSeg (r : Bool) : Segment where
  agent := ring2Cta r
  run σ :=
    let lhs := ((σ.cell (ring2InAddr r r)).readAs .nat).getD 0x7fcd
    let rhs := ((σ.cell (ring2RedAddr r r)).readAs .nat).getD 0x7fcd
    let sumBits := encodeBF16 (decodeBF16 lhs + decodeBF16 rhs)
    let σ1 := σ.putCell (ring2ObsLhsAddr r) (.of .nat lhs)
    let σ2 := σ1.putCell (ring2ObsRhsAddr r) (.of .nat rhs)
    some (σ2.putCell (ring2OutAddr r) (.of .nat sumBits))
  reads _ := {ring2InAddr r r, ring2RedAddr r r}
  writes _ := {ring2ObsLhsAddr r, ring2ObsRhsAddr r, ring2OutAddr r}

def ring2IdleSeg (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

/-- Stage-0 `putmem_signal_nbi_block` transfer from rank `r` to peer `!r` for segment `!r`. -/
def ring2Stage0Transfer (r : Bool) : Transfer where
  src := [ring2InAddr r (!r)]
  dst := [ring2RedAddr (!r) (!r)]
  completion := some ⟨.word (ring2RedFlagAddr (!r) (!r)), .set, 1, .shmem .release⟩
  nbi := Bool.true

/-- Computable 2-rank single-CTA fused ring S4 launch for `ring_reduce_scatter_repaired.py`
(our own newly written single-CTA fused ring, not the upstream form). -/
def t08Ring2Launch (vals : Ring2Partials) : Launch T08Ring2PC where
  program a :=
    ⟨fun pc => match pc with
      | .prodStore r s => if a == ring2Prod r s then ring2ProdSeg r s (vals.get r s) else ring2IdleSeg a
      | .stage1Add r => if a == ring2Cta r then ring2AddSeg r else ring2IdleSeg a
      | _ => ring2IdleSeg a,
     fun pc _ => match pc with
      | .prodStore r s =>
        if a == ring2Prod r s then
          .emitGroup ⟨ring2Prod r s, .bump ⟨.word (ring2InFlagAddr r s), .set, 1, .atomic .gpu .release⟩, .noValue⟩ []
            (fun _ => .stop)
        else .finish
      | .stage0WaitIn r =>
        if a == ring2Cta r then
          .emitGroup ⟨ring2Cta r, .wait (.word (ring2InFlagAddr r (!r))) .eq 1 (.atomic .gpu .acquire), .noValue⟩ []
            (fun _ => .stage0Put r)
        else .finish
      | .stage0Put r =>
        if a == ring2Cta r then
          .emitGroup ⟨ring2Cta r, .initiate (ring2Stage0Transfer r), .noValue⟩ []
            (fun _ => .stage1WaitIn r)
        else .finish
      | .stage1WaitIn r =>
        if a == ring2Cta r then
          .emitGroup ⟨ring2Cta r, .wait (.word (ring2InFlagAddr r r)) .eq 1 (.atomic .gpu .acquire), .noValue⟩ []
            (fun _ => .stage1WaitRed r)
        else .finish
      | .stage1WaitRed r =>
        if a == ring2Cta r then
          .emitGroup ⟨ring2Cta r, .wait (.word (ring2RedFlagAddr r r)) .eq 1 (.shmem .acquire), .noValue⟩ []
            (fun _ => .stage1Add r)
        else .finish
      | .stage1Add _ => .finish
      | .stop => .finish⟩
  start a :=
    if a == ring2Prod Bool.false Bool.false then some (.prodStore Bool.false Bool.false)
    else if a == ring2Prod Bool.false Bool.true then some (.prodStore Bool.false Bool.true)
    else if a == ring2Prod Bool.true Bool.false then some (.prodStore Bool.true Bool.false)
    else if a == ring2Prod Bool.true Bool.true then some (.prodStore Bool.true Bool.true)
    else if a == ring2Cta Bool.false then some (.stage0WaitIn Bool.false)
    else if a == ring2Cta Bool.true then some (.stage0WaitIn Bool.true)
    else none
  symm := ring2Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := writes

def t08Ring2Explorable (vals : Ring2Partials) : Explorable (t08Ring2Launch vals) where
  agents := [
    ring2Prod Bool.false Bool.false,
    ring2Prod Bool.false Bool.true,
    ring2Prod Bool.true Bool.false,
    ring2Prod Bool.true Bool.true,
    ring2Cta Bool.false,
    ring2Cta Bool.true
  ]
  starts a h := by
    simp only [t08Ring2Launch] at h
    split at h
    · rename_i e; simp at e; subst e; simp
    · split at h
      · rename_i e; simp at e; subst e; simp
      · split at h
        · rename_i e; simp at e; subst e; simp
        · split at h
          · rename_i e; simp at e; subst e; simp
          · split at h
            · rename_i e; simp at e; subst e; simp
            · split at h
              · rename_i e; simp at e; subst e; simp
              · simp at h
  footprint a pc _ := match pc with
    | .prodStore r s => if a == ring2Prod r s then [ring2InAddr r s] else []
    | .stage1Add r =>
      if a == ring2Cta r then
        [ring2InAddr r r, ring2RedAddr r r, ring2ObsLhsAddr r, ring2ObsRhsAddr r, ring2OutAddr r]
      else []
    | _ => []
  footprint_iff a pc _ p := by
    cases pc <;> simp only [t08Ring2Launch]
    · rename_i r s
      by_cases h : a = ring2Prod r s <;> simp [h, ring2ProdSeg, ring2IdleSeg]
    · simp [ring2IdleSeg]
    · simp [ring2IdleSeg]
    · simp [ring2IdleSeg]
    · simp [ring2IdleSeg]
    · rename_i r
      by_cases h : a = ring2Cta r
      · simp [h, ring2AddSeg]; tauto
      · simp [h, ring2IdleSeg]
    · simp [ring2IdleSeg]

def t08Ring2Init (sentinel redFlagInit : Nat) : DistState :=
  mkDistState 2 fun p =>
    if p == ring2InAddr Bool.false Bool.false || p == ring2InAddr Bool.false Bool.true ||
       p == ring2InAddr Bool.true Bool.false || p == ring2InAddr Bool.true Bool.true ||
       p == ring2RedAddr Bool.false Bool.false || p == ring2RedAddr Bool.false Bool.true ||
       p == ring2RedAddr Bool.true Bool.false || p == ring2RedAddr Bool.true Bool.true ||
       p == ring2OutAddr Bool.false || p == ring2OutAddr Bool.true ||
       p == ring2ObsLhsAddr Bool.false || p == ring2ObsLhsAddr Bool.true ||
       p == ring2ObsRhsAddr Bool.false || p == ring2ObsRhsAddr Bool.true then
      .of .nat sentinel
    else if p == ring2RedFlagAddr Bool.false Bool.false || p == ring2RedFlagAddr Bool.true Bool.true then
      .of .nat redFlagInit
    else
      .of .nat 0

def t08Ring2Obs : List (String × Addr) :=
  [("out0", ring2OutAddr Bool.false),
   ("out1", ring2OutAddr Bool.true),
   ("lhs0", ring2ObsLhsAddr Bool.false),
   ("rhs0", ring2ObsRhsAddr Bool.false),
   ("lhs1", ring2ObsLhsAddr Bool.true),
   ("rhs1", ring2ObsRhsAddr Bool.true)]

-- Self-check: from cleared flags (`redFlagInit = 0`), seeded S4 sampling on the 2-rank fused ring
-- completes with 0 stuck/cutoff and a unique final state matching exact BF16 addition
-- (`1.0 + 2.0 = 3.0 = 0x4040` on rank 0, `4.0 + 0.5 = 4.5 = 0x4090` on rank 1).
#guard Id.run do
  let vals : Ring2Partials := ⟨0x3f80, 0x3f00, 0x4000, 0x4080⟩ -- (1.0, 0.5), (2.0, 4.0)
  let X := t08Ring2Explorable vals
  let runs := samples X (t08Ring2Init 0x7fcd 0) 40 9101 16
  let complete := runs.filter (·.2.2 == .complete)
  let obs := (complete.map fun r =>
    t08Ring2Obs.map fun (k, addr) => (k, (r.2.1.mem.cell addr).readAs .nat)).eraseDups
  return complete.length == 16 &&
    obs == [[("out0", some 0x4040), ("out1", some 0x4090),
             ("lhs0", some 0x3f80), ("rhs0", some 0x4000),
             ("lhs1", some 0x4080), ("rhs1", some 0x3f00)]]

-- Negative control: from stale `red_flag = 1`, deterministic ring-first stepping observes the
-- stale sentinel `0x7fcd` in `rhs0` and `rhs1` before peer `putmem_signal_nbi_block` delivers!
def ring2StaleProbe (vals : Ring2Partials) (sentinel : Nat) (fuel : Nat) :
    Bool × Option Nat × Option Nat :=
  let X := t08Ring2Explorable vals
  let init := (t08Ring2Launch vals).initial (t08Ring2Init sentinel 1)
  let rec go (n : Nat) (s : Config T08Ring2PC) : Config T08Ring2PC :=
    match n with
    | 0 => s
    | k + 1 =>
      let ms := X.moves s
      -- Prefer ring CTA moves, then local-segment producers `(r, r)`, avoiding remote puts/deliveries.
      let pick :=
        ms.find? (fun ct => match ct.1 with
          | .agent a => a == ring2Cta Bool.false || a == ring2Cta Bool.true
          | .delivery _ => Bool.false)
        <|> ms.find? (fun ct => match ct.1 with
          | .agent a => a == ring2Prod Bool.false Bool.false || a == ring2Prod Bool.true Bool.true
          | .delivery _ => Bool.false)
        <|> ms.find? (fun ct => match ct.1 with
          | .agent _ => Bool.true
          | .delivery _ => Bool.false)
        <|> ms.head?
      match pick with
      | some (_, next) => go k next
      | none => s
  let sf := go fuel init
  let allDone := X.agents.all (fun a => (sf.pc a).isNone) && sf.pending.isEmpty
  (allDone,
   (sf.mem.cell (ring2ObsRhsAddr Bool.false)).readAs .nat,
   (sf.mem.cell (ring2ObsRhsAddr Bool.true)).readAs .nat)

#guard Id.run do
  let vals : Ring2Partials := ⟨0x3f80, 0x3f00, 0x4000, 0x4080⟩
  let (done, rhs0, rhs1) := ring2StaleProbe vals 0x7fcd 40
  return done && (rhs0 == some 0x7fcd || rhs1 == some 0x7fcd)

/-! ## 2. JSON runner for `tutorials-repaired-001` T04/T08 cases -/

private def jsonGetNat (j : Lean.Json) (k : String) : Except String Nat := do
  let v ← j.getObjVal? k
  v.getNat?

private def runT08RepairedCase (j : Lean.Json) : Except String Lean.Json := do
  let base ← runT08Case j
  let variant ← match j.getObjVal? "variant" with
    | .ok v => v.getStr?
    | .error _ => pure "mesh_fixed"
  let ringSamples ← match j.getObjVal? "ring_sample_count" with
    | .ok v => v.getNat?
    | .error _ => pure 32
  if variant != "ring_repaired" then
    return base
  -- Extract the representative cell (row 0, col 0) of each rank's two segments from `A_bits`, `B_bits`
  -- by re-running `runT08K19` on the logical matrices so the 2-rank fused ring S4 launch carries
  -- exact BF16 partial outputs from `VeriTile.Interp`.
  let kLocal ← jsonGetNat j "K_local"
  let blockK ← jsonGetNat j "BLOCK_K"
  let rowsLogical ← jsonGetNat j "rows_logical"
  let colsLogical ← jsonGetNat j "cols_logical"
  let aArr ← (← j.getObjVal? "A_bits").getArr?
  let bArr ← (← j.getObjVal? "B_bits").getArr?
  let bm := rowsLogical / 2
  let bn := colsLogical / 2
  let chunkLen := bm * colsLogical
  let mut segBits : Array (Array Nat) := #[]
  for r in [:2] do
    let aR ← (aArr[r]!).getArr? >>= fun a => a.mapM (·.getNat?)
    let bR ← (bArr[r]!).getArr? >>= fun a => a.mapM (·.getNat?)
    let cRaw ← runT08K19 aR bR rowsLogical colsLogical kLocal bm bn blockK
    let s0 := encodeBF16 (cRaw[0]!)
    let s1 := encodeBF16 (cRaw[chunkLen]!)
    segBits := segBits.push #[s0, s1]
  let vals : Ring2Partials := ⟨
    (segBits[0]!)[0]!,
    (segBits[0]!)[1]!,
    (segBits[1]!)[0]!,
    (segBits[1]!)[1]!
  ⟩
  let expectedOut0 := encodeBF16 (decodeBF16 vals.p00 + decodeBF16 vals.p10)
  let expectedOut1 := encodeBF16 (decodeBF16 vals.p11 + decodeBF16 vals.p01)
  -- Exhaustive probe at `fuel = 8, reduce = true` to measure state-space size, plus sound seeded
  -- S4 sampling over complete schedules (`VeriTile.Dist.Explore.Sample.samples`, sound by
  -- `sampledFinals_sub`), plus stale `red_flag = 1` negative control.
  let X := t08Ring2Explorable vals
  let probeRep := explore X (t08Ring2Init 0x7fcd 0) t08Ring2Obs 8 Bool.true
  let runs := samples X (t08Ring2Init 0x7fcd 0) 40 9201 ringSamples
  let complete := runs.filter (·.2.2 == .complete)
  let stuck := (runs.filter (·.2.2 == .stuck)).length
  let cutoff := (runs.filter (·.2.2 == .cutoff)).length
  let uniqObs := (complete.map fun r =>
    t08Ring2Obs.map fun (k, addr) => (k, (r.2.1.mem.cell addr).readAs .nat)).eraseDups
  let allMatchExpected := uniqObs == [[
    ("out0", some expectedOut0),
    ("out1", some expectedOut1),
    ("lhs0", some vals.p00),
    ("rhs0", some vals.p10),
    ("lhs1", some vals.p11),
    ("rhs1", some vals.p01)
  ]]
  let (staleDone, staleRhs0, staleRhs1) := ring2StaleProbe vals 0x7fcd 40
  let staleObserved := staleDone && (staleRhs0 == some 0x7fcd || staleRhs1 == some 0x7fcd)
  let ringObj := Lean.Json.mkObj [
    ("exhaustive_fuel8_truncated", Lean.toJson probeRep.truncated),
    ("exhaustive_fuel8_complete", Lean.toJson probeRep.schedules),
    ("sampled_count", Lean.toJson ringSamples),
    ("sampled_complete", Lean.toJson complete.length),
    ("sampled_stuck", Lean.toJson stuck),
    ("sampled_cutoff", Lean.toJson cutoff),
    ("distinct_finals", Lean.toJson uniqObs.length),
    ("all_finals_match_bf16_k21", Lean.toJson allMatchExpected),
    ("expected_out0_bits", Lean.toJson expectedOut0),
    ("expected_out1_bits", Lean.toJson expectedOut1),
    ("stale_red_flag_observed_sentinel", Lean.toJson staleObserved)
  ]
  match base with
  | .obj kvs => return .obj (kvs.insert "s4_ring2" ringObj)
  | _ => throw "unexpected non-object JSON from runT08Case"

/-- CLI entrypoint reading a JSON specification file and writing a JSON result file. -/
def runCli (args : List String) : IO UInt32 := do
  let [inPath, outPath] := args | do
    IO.eprintln "usage: TutorialsRepaired001InterpCompare <input.json> <output.json>"
    return 2
  let text ← IO.FS.readFile inPath
  let j ← IO.ofExcept (Lean.Json.parse text)
  let t04Cases ← IO.ofExcept ((← IO.ofExcept (j.getObjVal? "t04")).getArr?)
  let t08Cases ← IO.ofExcept ((← IO.ofExcept (j.getObjVal? "t08")).getArr?)
  let mut t04Out : Array Lean.Json := #[]
  for c in t04Cases do
    t04Out := t04Out.push (← IO.ofExcept (runT04Case c))
  let mut t08Out : Array Lean.Json := #[]
  for c in t08Cases do
    t08Out := t08Out.push (← IO.ofExcept (runT08RepairedCase c))
  let out := Lean.Json.mkObj [
    ("t04", Lean.Json.arr t04Out),
    ("t08", Lean.Json.arr t08Out)
  ]
  IO.FS.writeFile outPath (out.pretty ++ "\n")
  return 0

end VeriTile.Tests.TutorialsRepaired001InterpCompare
