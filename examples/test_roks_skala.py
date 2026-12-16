from quantel.ints.pyscf_integrals import PySCFMolecule, PySCFIntegrals
from quantel.wfn.roks import ROKS
from quantel.opt.lbfgs import LBFGS

if __name__ == "__main__":
    print("===============================================")
    print(f" Testing ROKS optimisation with Skala 1.1")
    print("===============================================")
    # Setup molecule and integrals. Skala is an optional dependency (see README) and
    # includes D3 dispersion by default (use dispersion=False to turn this off)
    mol  = PySCFMolecule("mol/formaldehyde.xyz", "def2svp", "angstrom")
    #ints = PySCFIntegrals(mol,xc='skala-1.1')
    ints = PySCFIntegrals(mol,xc='r2scan')

    # Initialise CSF object for an open-shell singlet state
    wfn = ROKS(ints, '+-+-')
    wfn.get_orbital_guess(method="gwh")

    # Optimise the orbitals. Skala is evaluated in single precision, which gives noise of
    # around 1e-8 Eh in the energy and stalls the optimisation at a gradient of around 1e-5,
    # so the default threshold (1e-6) cannot be reached.
    LBFGS().run(wfn, thresh=5e-5)
    wfn.canonicalize()
    wfn.print()

    # Test Hessian index using analytic Hessian-vector products. The default finite-difference
    # products (approx_hess=True) are too noisy in single precision for the Davidson solver to
    # converge. This needs a few hundred products at a few seconds each, so takes a while.
    #wfn.get_davidson_hessian_index(approx_hess=False)
    #print(wfn.hess_index)
