from quantel.ints.pyscf_integrals import PySCFMolecule, PySCFIntegrals
from quantel.wfn.roks import ROKS
from quantel.opt.lbfgs import LBFGS

if __name__ == "__main__":
    print("===============================================")
    print(f" Testing ROKS optimisation with Skala 1.1")
    print("===============================================")
    # Setup molecule and integrals. Skala is an optional dependency (see README). It is evaluated
    # in double precision and includes D3 dispersion by default (use skala_double=False to run the
    # published single precision model, and dispersion=False to turn off the dispersion correction)
    mol  = PySCFMolecule("mol/formaldehyde.xyz", "def2svp", "angstrom")
    ints = PySCFIntegrals(mol,xc='skala-1.1')

    # Initialise CSF object for an open-shell singlet state
    wfn = ROKS(ints, '+-+-')
    wfn.get_orbital_guess(method="gwh")

    # Optimise the orbitals
    LBFGS().run(wfn)
    wfn.canonicalize()
    wfn.print()

    # Test Hessian index. With Skala this needs a few hundred Hessian-vector products at a
    # few seconds each, so takes a while.
    #wfn.get_davidson_hessian_index()
    #print(wfn.hess_index)
