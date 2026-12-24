import bench.tilelang.deepep_v1.intranode.NcAdmission
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatch
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombine

/-! # #2804 F9: the reference admissions leave every existing DeepEP program unchanged

Each pair is an elaborated DeepEP program that main `c0b79d001` already produced, before any
#2804 F9 parser admission, and the `hash` and length of its `reprStr` computed there. A later
admission that changes how any of these programs elaborates fails here. -/
namespace VeriTile.Bench.References.ReferenceRegression
open VeriTile.TileLang VeriTile.Bench.References

def recorded : List (Program × UInt64 × Nat) :=
  [(GetDispatchLayout.program, 10437606102793212646, 32836),
   (CachedNotifyDispatch.program, 7775269188005770541, 4227),
   (CachedNotifyCombine.program, 2996134867748321626, 20279),
   (NcAdmission.k25Original, 657668639433608918, 95964),
   (NcAdmission.k25Repaired, 1549943086015651235, 95749),
   (NcAdmission.k26Original, 3558550932304429226, 72419),
   (NcAdmission.k26Repaired, 5286359280341837608, 72204),
   (NcAdmission.k28Original, 5273140331477417338, 92263),
   (NcAdmission.k28Repaired, 7029055137407317521, 91788),
   (NcAdmission.k28OnlyDC312, 9629561826240602467, 92021)]

#guard recorded.all fun (p, h, n) => hash (reprStr p) == h && (reprStr p).length == n

end VeriTile.Bench.References.ReferenceRegression
