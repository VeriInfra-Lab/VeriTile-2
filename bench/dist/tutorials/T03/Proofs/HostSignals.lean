import bench.dist.tutorials.T03.Correct

namespace VeriTile.Bench.T03.FirstHost
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend Publication
open private typedArgs from bench.dist.tutorials.T03.Kernels

/-- The fixed host allocates two symmetric banks. Each rank supplies its signed
storage before the first K3 call, after the host initialization barrier. -/
abbrev Banks := Fin 2 → Fin 4 → List MemCell

def firstSignal : Nat := 10 + 1
def firstBank : Fin 2 := ⟨firstSignal % 2, Nat.mod_lt _ (by decide)⟩

/-- Validate the active four-word bank on each rank with the K3 launch's own
NVSHMEM view. The inactive bank is not an argument to this kernel. -/
def admit (storage : Banks) (payload : DistState) : Except String DistState := do
  unless payload.numRanks = 4 do throw "T03 signal: expected four ranks"
  let rows ← (List.finRange 4).mapM fun r => do
    let row := storage firstBank r
    unless row.length = 4 do throw "T03 signal: expected four words per rank"
    row.zipIdx.mapM fun (cell, slot) => do
      let some view := (typedArgs r 1).signalRegion (signalAt r slot)
        | throw "T03 signal: undeclared word"
      view.fromStorage "T03 signal" cell
  return { payload with cell := fun p =>
    match p.space with
    | .global r =>
      if p.region = "flag" then
        match rows[r]? >>= (·[p.offset]?) with
        | some count => .of .nat count
        | none => payload.cell p
      else payload.cell p
    | _ => payload.cell p }

/-- Signed zeros written by zero_() on both banks on all four ranks. -/
def initialized : Banks := fun _ _ => List.replicate 4 (.of .int 0)

/-- Both bytes are read back after the first active bank has been imported.
The host barrier is assumed to have completed. Other CTAs and later benchmark
rounds are outside this two-byte K3 projection. -/
theorem first_chunk_from_host (w : CellWrites) (payload : DistState) (x : Fin 4 → Fin 2 → Byte)
    (ranks : payload.numRanks = 4) (inputs : Inputs x payload) :
    ∃ typed pre f, admit initialized payload = .ok typed ∧
      Run (launch Bool.true w) ((launch Bool.true w).initial typed) [.agent sender,.agent sender] pre ∧
      Run (launch Bool.true w) pre [.delivery 1,.agent receiver,.agent receiver] f ∧
      f.history.getLast? = some (.issued receiver poll) ∧
      ∀ i : Fin 2, ((f.mem.cell (byteAt 1 i)).readAs .int).map (fun z => (z : ℝ)) =
        some (allGather (tensor x) 1 (finProdFinEquiv ((0 : Fin 4),i),())) := by
  obtain ⟨n,cells,ctx⟩ := payload
  change n = 4 at ranks
  subst n
  let payload : DistState := ⟨4,cells,ctx⟩
  let typed : DistState := (admit initialized payload).toOption.getD payload
  have ok : admit initialized payload = .ok typed := by rfl
  have values : Inputs x typed := by
    intro r i
    exact inputs r i
  obtain ⟨pre,f,h⟩ := first_chunk w typed x values (by rfl)
  exact ⟨typed,pre,f,ok,h⟩

#axiomsClean first_chunk_from_host
#print_trust_assumptions first_chunk_from_host

end VeriTile.Bench.T03.FirstHost
