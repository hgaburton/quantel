#!/usr/bin/python

from quantel.utils.linalg import orthogonalisation_matrix, utri_idx
from quantel import MOintegrals
from pyscf.df import DF, make_auxbasis
from pyscf.scf.hf import SCF
import numpy as np
import scipy.special
from pyscf import dft, gto, ao2mo, fci

class PySCFMolecule(gto.Mole):
    """Wrapper class to call molecule functions from PySCF"""
    def __init__(self,_atom,_basis,_unit,charge=0,spin=0, symmetry=False):
        """Initialise the PySCF molecule
                _atom  : str
                    The path to the atom file
                _basis : str
                    The basis set
                _unit  : str
                    The unit of the atom file (Angstrom or Bohr)
                _charge : int
                    Charge of molecule (default = 0)
                _spin  : int
                    Spin ms value (defualt = 0)
        """
        # Get spin from 2nd line of atom file
        # Initialise underlying PySCF molecule
        super().__init__(atom=_atom,basis=_basis,unit=_unit,spin=spin,charge=charge)
        self.atom = _atom
        self.unit = _unit
        self.symmetry = symmetry 
        self.build()
    
    def nalfa(self):
        """Return the number of alpha electrons"""
        return self.nelec[0]
    
    def nbeta(self):
        """Return the number of beta electrons"""
        return self.nelec[1]
    
    def natom(self):
        """Return the number of atoms"""
        return len(self.atom)
        
    def multiplicity(self):
        """Return the multiplicity of the molecule"""
        return self.spin + 1
    
    def print(self):
        """Print the molecular coordinates in the same way as quantel.LibintInterface"""
        for ID, coords in self._atom:
            print("  {:>4s}: {: 10.6f}  {: 10.6f}  {: 10.6f}".format(ID,coords[0],coords[1],coords[2]))


def is_skala_functional(xc):
    """Check if the functional name refers to a Skala neural functional, e.g. 'skala-1.1'"""
    return isinstance(xc,str) and xc.strip().lower().startswith("skala")

class PySCFIntegrals:
    """Wrapper class to call integral functions from PySCF"""
    #"MGGA_C_TPSS"
    def __init__(self,mol,xc=None,kscale=1.0,with_df=False,auxbasis=None,dispersion=None,skala_double=True):
        """ Initialise the PySCF interface from PySCF molecule
                mol : PySCFMolecule
                    The PySCF molecule object
                xc  : str
                    The exchange-correlation functional. This can be any PySCF functional,
                    or a Skala neural functional such as 'skala-1.1' (requires the skala package)
                dispersion : bool
                    Include the D3 dispersion correction for Skala functionals (default = True).
                    Dispersion corrections are not available for other functionals.
                skala_double : bool
                    Evaluate Skala functionals in double precision (default = True). If False, use the
                    published single precision model, which is faster but gives noise of around 1e-8 Eh
                    in the energy and cannot converge orbital gradients below around 1e-5.
        """
        self.mol = mol
        self.kscale = kscale

        # Initialise overlap matrix and orthogonalisation matrix
        self.S = self.mol.intor("int1e_ovlp")
        self.X = orthogonalisation_matrix(self.S)
        # Initialise one-electron integrals
        self.oei = self.mol.intor("int1e_kin") + self.mol.intor("int1e_nuc")
        self.xc = xc
        self.edisp = 0.0
        if(dispersion and not is_skala_functional(self.xc)):
            raise NotImplementedError("Dispersion corrections are only available for Skala functionals")
        if(is_skala_functional(self.xc)):
            # Skala is an optional dependency, so the interface is only imported when it is needed
            from quantel.ints.skala_interface import setup_skala
            self.ni, self.grid, self.edisp = setup_skala(self.mol, self.xc, dispersion=(dispersion is not False),
                                                             double=skala_double)
            # Skala functionals contain no exact exchange
            self.omega, self.alpha, self.hybrid_K = 0.0, 0.0, 0.0
        elif(self.xc is not None):
            # Initialise the grid for numerical integration
            self.grid = dft.gen_grid.Grids(self.mol)
            # Initialise numerical integration
            self.ni = dft.numint.NumInt()
            # Get range-separation and hybrid coefficients
            self.omega, self.alpha, self.hybrid_K = self.ni.rsh_and_hybrid_coeff(self.xc)
        else:
            self.grid = None
            self.ni = None
            self.omega = 0.0
            self.alpha = 0.0
            self.hybrid_K = 1.0
        
        # Add support for density fitting
        self.with_df = with_df
        if(self.with_df):
            self.df = DF(self.mol)
            self.df.auxbasis = make_auxbasis(self.mol)
            self.df.build()
            self.get_jk = self.df.get_jk
        else:
            self.scf = SCF(self.mol)
            self.get_jk = self.scf.get_jk
    
    def __str__(self):
        """Return a string representation of the integral object"""
        return f"<quantel.ints.pyscf_integrals.PySCFIntegrals: nbsf={self.nbsf()}, xc={self.xc}, with_df={self.with_df}>"
    
    def molecule(self):
        """Return the molecule object"""
        return self.mol

    def nbsf(self):
        """Return the number of basis functions"""
        return self.mol.nao
    
    def nmo(self):
        """Return the number of molecular orbitals"""
        return self.mol.nao
    
    def scalar_potential(self):
        """Return the nuclear repulsion energy"""
        return self.mol.energy_nuc()

    def dispersion_energy(self):
        """Return the dispersion correction to the xc functional (zero unless using a Skala functional)"""
        return self.edisp

    def overlap_matrix(self):
        """Return the overlap matrix"""
        return self.S
    
    def oei_matrix(self,spin=None):
        """Return the one-electron integrals"""
        return self.oei
    
    def orthogonalization_matrix(self):
        """Return the orthogonalisation matrix"""
        return self.X
    
    def dipole_matrix(self,origin=None):
        """Return the dipole matrix"""
        if origin is None:
            origin = np.zeros(3)
        else:
            origin = np.asarray(origin, dtype=np.float64)

        # Get nuclear dipole    
        charges = self.mol.atom_charges()
        coords  = self.mol.atom_coords()
        nucl_dip = np.einsum('i,ix->x',charges,coords - origin[None,:])

        # Get AO dipole matrices
        ao_dip = self.mol.intor_symmetric('int1e_r', comp=3)
        return nucl_dip, ao_dip

    def build_J(self,vdJ,hermi=0):
        """ Build Coulomb matrices for multiple sets of densities
            Args:
                vdJ : ndarray
                    The Coulomb matrices
            Returns:
                ndarray : The Coulomb matrix
        """
        vJ, _ = self.get_jk(dm=(vdJ,vdJ), hermi=hermi, with_k=False)
        return vJ[0]
    
    def build_JK(self,vd,hermi=0,Kxc=False):
        """ Build Coulomb and Exchange matrices for multiple sets of densities
            Args:
                vd : ndarray
                    The density matrices
                hermi : int
                    0 if dm is not Hermitian, 1 if it is.
                Kxc : bool
                    Return the scaled exchange matrix for the xc functional if true
            Returns:
                ndarray : The Coulomb matrix
                ndarray : The pure Exchange matrix
                ndarray : The scaled Exchange matrix for xc functional
        """
        vJ, vK = self.get_jk(dm=vd, hermi=hermi)
        vKfunc = vK
        if (self.xc is None):
            pass
        elif self.ni.libxc.is_hybrid_xc(self.xc):
            if(self.omega == 0):
                vKfunc = vK * self.hybrid_K
            elif self.alpha == 0: # LR=0, only SR exchange
                _, vKfunc = self.get_jk(dm=vd, hermi=hermi, omega=-self.omega, with_j=False)
                vKfunc *= self.hybrid_K
            elif self.hybrid_K == 0: # SR=0, only LR exchange
                _, vKfunc = self.get_jk(dm=vd, hermi=hermi, omega=self.omega, with_j=False)
                vKfunc *= (self.alpha)
            else: # SR and LR different ratios
                _, vKlr = self.get_jk(dm=vd, hermi=hermi, omega=self.omega, with_j=False)
                vKfunc = vK * self.hybrid_K + (self.alpha - self.hybrid_K) * vKlr
        else:
            vKfunc *= 0

        if Kxc:
            return vJ, vK, vKfunc
        else:
            return vJ, vK


    
    def build_vxc(self,dms,hermi=0):
        """ Build the exchange-correlation potential
            Args:
                dma : ndarray
                    The alpha density matrix
                dmb : ndarray
                    The beta density matrix
            Returns:
                float : The exchange-correlation energy
                ndarray : The alpha exchange-correlation potential
                ndarray : The beta exchange-correlation potential   
        """
        if(self.xc is None):
            return 0, (np.zeros_like(dms[0]), np.zeros_like(dms[1]))
        return self.ni.nr_uks(self.mol, self.grid, self.xc, dms, hermi=hermi)[1:]
    
    def oei_ao_to_mo(self, C1, C2, spin=None):
        """ Transform the one-electron integrals from AO to MO basis
            Args:
                C1 : ndarray
                    The alpha MO coefficients
                C2 : ndarray
                    The beta MO coefficients
            Returns:
                ndarray : The transformed one-electron integrals
        """
        return np.linalg.multi_dot([C1.T, self.oei, C1])

    def tei_array(self,spin1=None,spin2=None):
        """ Return an array containing the AO eri integrals"""
        n = self.nbsf()
        return np.reshape(self.mol.intor("int2e", aosym="s1"),(n,n,n,n))#.transpose(0,2,1,3)
    
    def tei_ao_to_mo(self, C1, C2, C3, C4, alpha1, alpha2):
        """ Transform the two-electron integrals from AO to MO basis. Order is <12|34> (physicists)
            Args:
                C1 : ndarray
                    The alpha MO coefficients
                C2 : ndarray
                    The beta MO coefficients
                C3 : ndarray
                    The alpha MO coefficients
                C4 : ndarray
                    The beta MO coefficients
                alpha1 : bool
                    Spin of the first electron
                alpha2 : bool
                    Spin of the second-electron
            Returns:
                ndarray : The transformed two-electron integrals
        """
        self.eri = self.mol.intor("int2e", aosym="s1")
        # NOTE, need to convert from physicists to chemists notation <12|34> = (13|24)
        mo_eri = ao2mo.incore.general(self.eri, (C1,C3,C2,C4), compact=False)
        mo_eri = mo_eri.transpose(0,2,1,3)
        # Return antisymmetrised two-electron integrals as appropriate
        if(alpha1 == alpha2):
            return mo_eri - mo_eri.transpose(0,1,3,2)
        else:
            return mo_eri
        
    def cache_xc_kernel(self, mo_coeff, mo_occ, spin):
        """ Cache the exchange-correlation kernel for given densities
            Args:
                dma : ndarray
                    The alpha density matrix
                dmb : ndarray
                    The beta density matrix
        """
        return self.ni.cache_xc_kernel(self.mol, self.grid, self.xc, mo_coeff, mo_occ, spin)
    
    def uks_fxc(self, dm1, rho0, vxc, fxc, hermi=0):
        """ Compute the fxc kernel for first-order density dm1 with precomputed rho0, vxc, fxc.
            Args:
                dm1 : 2 x ndarray
                    The first-order density matrix [dm1a,dm1b]
                rho0 : ndarray
                    The zeroth-order density on the grid (used to define the kernel)
                vxc : ndarray
                    The exchange-correlation potential on the grid
                fxc : ndarray
                    The exchange-correlation kernel on the grid
            Returns:
                ndarray : The fxc contribution to the Fock matrix as [alpha,beta]
        """
        return self.ni.nr_uks_fxc(self.mol,self.grid,self.xc,None,dm1,0,hermi=hermi,rho0=rho0,vxc=vxc,fxc=fxc)

class PySCF_MO_Integrals:
    """Wrapper class to call integral functions from PySCF"""
    def __init__(self, ints):
        """ Initialise the PySCF interface from PySCF molecule
                ints : PySCFIntegrals
                    The PySCF integrals object
        """
        # Save the integral object
        self.ints = ints

    def nbsf(self):
        """Return the number of basis functions"""
        return self.ints.nbsf()

    def nmo(self):
        """Return the number of molecular orbitals"""
        return self.ints.nmo()
    
    def nact(self):
        """Return the number of active orbitals"""
        if not hasattr(self, 'm_nact'):
            raise ValueError("Active orbitals have not been initalised")
        return self.m_nact
    
    def scalar_potential(self):
        """Return the nuclear repulsion energy"""
        return self.Vc
    
    def oei_matrix(self, alfa1):
        """ Return the one-electron integrals in MO basis
            Args:
                alfa1 : int
                    The spin of the electron
            Returns:
                ndarray : The one-electron integrals in MO basis
        """
        return self.oei_a if alfa1 else self.oei_b
    
    def tei_array(self, alfa1, alfa2):
        """ Return the two-electron integrals in MO basis
            Args:
                alfa1 : int
                    The spin of the first electron
                alfa2 : int
                    The spin of the second electron
            Returns:
                ndarray : The two-electron integrals in MO basis
        """
        if(alfa1 and alfa2):
            return self.tei_aa
        elif(alfa1 and not alfa2):
            return self.tei_ab
        elif((not alfa1) and (not alfa2)):
            return self.tei_bb
        else:
            raise ValueError("Invalid spin combination")
        
    def compute_core_potential(self,Ccore,Cact):
        """ Compute the core potential
            Returns:
                ndarray : The core potential
        """
        if(Ccore.shape[1] > 0):
            # Compute core density
            Pcore = Ccore @ Ccore.T
            # Compute inactive JK matrix (2J-K) in AO basis
            J,K = self.ints.build_JK(Pcore)
            JK = 2*J[0] - K[0]

            # Compute scalar core energy 
            Hao = self.ints.oei_matrix()
            Vc = 2 * np.einsum('pq,pq', Hao + 0.5 * JK, Pcore)

            # Compute core potential in MO basis
            Vc_oei = Cact.T @ (JK @ Cact)
        else:
            Vc = 0.0
            Vc_oei = np.zeros((Cact.shape[1],Cact.shape[1]))
        return Vc, Vc_oei

    def compute_scalar_potential(self):
        """ Compute the scalar potential """
        return self.ints.scalar_potential()

    def compute_oei(self,C,alpha):
        """ Compute the one-electron integrals
            Args:
                alpha : bool
                    The spin of the electron
        """
        return C.T @ (self.ints.oei_matrix(alpha) @ C)
        
    def compute_tei(self, C, alpha1, alpha2):
        """ Compute the two-electron integrals
            Args:
                alpha1 : bool
                    The spin of the first electron
                alpha2 : bool
                    The spin of the second electron
        """
        return self.ints.tei_ao_to_mo(C,C,C,C,alpha1,alpha2)
    
    def compute_tei_from_JK(self, C, antisym=False):
        """ Compute the two-electron integrals from JK build
            Args:
                antisym : bool
                    Whether to return antisymmetrised integrals for same-spin
        """
        # Get dimensions
        nmo = C.shape[1]
        npair = nmo*(nmo+1)//2
        # Initialize eri array
        tei = np.zeros((nmo,nmo,nmo,nmo))
        # Build density matrices for each pair of MOs
        vd = np.zeros((npair,self.ints.nbsf(),self.ints.nbsf()))
        for p in range(nmo):
            for q in range(p,nmo):
                vd[utri_idx(p,q,nmo)] = np.outer(C[:,p],C[:,q])
        # Build JK matrices
        vJ = self.ints.build_multiple_J(vd,hermi=0)
        for p in range(nmo):
            for q in range(p,nmo):
                tei[p,:,q,:] = C.T @ (vJ[utri_idx(p,q,nmo)] @ C)
                tei[q,:,p,:] = tei[p,:,q,:].T
        if(antisym):
            tei = tei - tei.transpose(0,1,3,2)
        return tei

    def update_orbitals(self, C, ncore, nactive, with_JK=False):
        """ Update the active orbitals and integrals
            Args:
                C : ndarray
                    The MO coefficients
                ncore : int
                    The number of core orbitals
                nactive : int
                    The number of active orbitals
        """
        self.m_ncore = ncore
        self.m_nact  = nactive
        self.m_C = C.copy()
        self.m_Ccore = C[:,:ncore].copy()
        self.m_Cact = C[:,ncore:ncore+nactive].copy()

        self.Vc, self.Vc_oei = self.compute_core_potential(self.m_Ccore, self.m_Cact)
        self.Vc += self.compute_scalar_potential()
        self.oei_a  = self.compute_oei(self.m_Cact,True) + self.Vc_oei
        self.oei_b  = self.compute_oei(self.m_Cact,False) + self.Vc_oei
        if(with_JK):
            self.tei_aa = self.compute_tei_from_JK(self.m_Cact,antisym=True)
            self.tei_ab = self.compute_tei_from_JK(self.m_Cact,antisym=False)
            self.tei_bb = self.compute_tei_from_JK(self.m_Cact,antisym=True)
        else:
            self.tei_aa = self.compute_tei(self.m_Cact,True,True)
            self.tei_ab = self.compute_tei(self.m_Cact,True,False)
            self.tei_bb = self.compute_tei(self.m_Cact,False,False)

    def dipole_matrix(self):
        """ Return the dipole matrix in MO basis
            Returns:
                ndarray : The dipole matrix in MO basis
        """
        nucl_dip, ao_dip = self.ints.dipole_matrix()
        mo_dip = np.einsum('xij,ip,jq->xpq',ao_dip,self.m_C,self.m_C,optimize="optimal")
        nmo = self.m_C.shape[1]
        mo_dip = np.zeros((3,nmo,nmo))
        for i in range(3):
            mo_dip[i] = self.m_C.T @ ao_dip[i] @ self.m_C
            mo_dip[i] += nucl_dip[i] * np.eye(nmo)
        return mo_dip
            
    def get_quantel_ints(self):
        """ Convert to quantel MOintegrals object
            Returns:
                MOintegrals : The quantel MOintegrals object
        """
        if not hasattr(self, 'Vc'):
            raise ValueError("Molecular integrals have not been computed yet")
        if not hasattr(self, 'oei_a'):
            raise ValueError("Molecular integrals have not been computed yet")
        if not hasattr(self, 'tei_ab'):
            raise ValueError("Molecular integrals have not been computed yet")
        return MOintegrals(self.Vc, self.oei_a, self.tei_ab, self.m_nact)

class PySCF_CIspace:
    """Class to compute the CI space for a given molecule"""
    def __init__(self, mo_ints, nmo, nalfa, nbeta):
        """
        Initialise the CI space
            Args:
                mo_ints : PySCF_MO_Integrals
                    The PySCF integrals object
                nmo     : int
                    The number of molecular orbitals
                nalfa   : int
                    The number of alpha electrons
                nbeta   : int
                    The number of beta electrons
        """
        # Save the integrals object
        self.m_ints = mo_ints
        self.m_nmo = nmo
        self.m_nalfa = nalfa
        self.m_nbeta = nbeta
        self.nelec = (nalfa, nbeta)
        # Initialise FCI solver
        self.fcisolver = fci.direct_spin1


    def ndeta(self):
        return scipy.special.comb(self.m_nmo,self.m_nalfa).astype(int)
    def ndetb(self):
        return scipy.special.comb(self.m_nmo,self.m_nbeta).astype(int)
    def ndet(self):
        return self.ndeta() * self.ndetb()
    def nalfa(self):
        return self.m_nalfa
    def nbeta(self):
        return self.m_nbeta
    
    def build_Hmat(self):
        """ Build the CI Hamiltonian matrix
            Returns:
                ndarray : The CI Hamiltonian matrix
        """
        h1 = self.m_ints.oei_matrix(True)
        h2 = self.m_ints.tei_array(True,False).transpose(0,2,1,3)
        return self.fcisolver.pspace(h1,h2,self.m_nmo,self.nelec,np=self.ndet())[1] + np.eye(self.ndet()) * self.m_ints.scalar_potential()
    
    def rdm1(self, civec, spin):
        """ Compute the one-particle density matrix
            Args:
                civec : ndarray
                    The CI vector
            Returns:
                ndarray : The one-particle density matrix
        """
        rdm1a, rdm1b = self.fcisolver.make_rdm1s(civec,self.m_nmo,self.nelec)
        if(spin): return rdm1a
        else: return rdm1b
            
    def rdm2(self, civec, spin1, spin2):
        """ Compute the two-particle density matrix
            Args:
                civec : ndarray
                    The CI vector
            Returns:
                ndarray : The two-particle density matrix
        """
        dm2aa, dm2ab, dm2bb = self.fcisolver.make_rdm12s(civec,self.m_nmo,self.nelec)[1]
        if(spin1 and spin2): return dm2aa.transpose(0,2,1,3)
        if(spin1 and not spin2): return dm2ab.transpose(0,2,1,3)
        if(not spin1 and not spin2): return dm2bb.transpose(0,2,1,3)

    def trdm1(self, cibra, ciket, spin):
        """ Compute the transition one-particle density matrix
        """
        trdm1a, trdm1b = self.fcisolver.trans_rdm1s(cibra,ciket,self.m_nmo,self.nelec)
        if(spin): return trdm1a
        else: return trdm1b

    def trdm2(self, cibra, ciket,  spin1, spin2):
        """ Compute the transition one-particle density matrix
        """
        tdm2aa, tdm2ab, tdm2ba, tdm2bb = self.fcisolver.trans_rdm12s(cibra,ciket,self.m_nmo,self.nelec)[1]
        if(spin1 and spin2): return tdm2aa.transpose(0,2,1,3)
        if(spin1 and not spin2): return tdm2ab.transpose(0,2,1,3)
        if(not spin1 and not spin2): return tdm2bb.transpose(0,2,1,3)
