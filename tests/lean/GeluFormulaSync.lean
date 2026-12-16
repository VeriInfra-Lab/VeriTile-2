/-
Definitional consistency gate between the kernel-side GeLU definitions in
`VeriTile.Examples.ApproxGeLU.Kernel` and the standalone math-side mirrors in
`VeriTile.Math.GeluTaylor20Cert`.
-/
import VeriTile.Examples.ApproxGeLU.Kernel
import VeriTile.Math.GeluTaylor20Cert

namespace VeriTile.Tests.GeluFormulaSync

/-- `exactGeLUScalar` agrees definitionally with `exactGeLUScalarForCert`. -/
theorem exactGeLUScalar_eq_forCert :
    VeriTile.Examples.exactGeLUScalar = VeriTile.Math.exactGeLUScalarForCert := rfl

/-- `approxGeLUScalar` agrees definitionally with `approxGeLUScalarForCert`. -/
theorem approxGeLUScalar_eq_forCert :
    VeriTile.Examples.approxGeLUScalar = VeriTile.Math.approxGeLUScalarForCert := rfl

end VeriTile.Tests.GeluFormulaSync
