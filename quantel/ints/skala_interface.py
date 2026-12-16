#!/usr/bin/python3
""" Interface to the Skala neural exchange-correlation functionals (https://github.com/microsoft/skala)

    Skala and PyTorch are optional dependencies, so this module is only imported by
    PySCFIntegrals when a Skala functional is requested (e.g. xc='skala-1.1').
"""
import logging
import warnings
import numpy as np

try:
    import torch
    from skala.functional import load_functional
    from skala.pyscf.numint import SkalaNumInt
    from skala.pyscf.grids import UnsortableGrids
    from skala.pyscf.features import chunked_features
except ImportError as err:
    raise ImportError("Skala functionals require the optional 'skala' package and PyTorch "
                      "(e.g. 'conda install -c conda-forge skala' or 'pip install skala')") from err


class _ChunkSizeFilter(logging.Filter):
    """ The kernel contraction deliberately uses the smallest possible grid chunks (one atom at a time),
        for which Skala prints an 'Adjusted chunk size' warning on every call. Silence this message only."""
    def filter(self, record):
        return "Adjusted chunk size" not in record.getMessage()

logging.getLogger("skala.pyscf.features").addFilter(_ChunkSizeFilter())


def _format_uks_dm(dms):
    """ Convert density matrices to a [alpha,beta] array, following the PySCF convention
        that a single 2D matrix is the total density of a closed-shell system."""
    dms = np.asarray(dms, dtype=np.float64)
    if(dms.ndim == 2):
        dms = np.stack((0.5 * dms, 0.5 * dms))
    if(dms.ndim != 3 or dms.shape[0] != 2):
        raise ValueError(f"Cannot interpret density matrices with shape {dms.shape} as [alpha,beta]")
    return np.ascontiguousarray(dms)


class QuantelSkalaNumInt(SkalaNumInt):
    """ Adapter that exposes the Skala functional through the subset of the pyscf.dft.numint.NumInt
        interface that is used by PySCFIntegrals.

        Skala is evaluated by automatic differentiation with respect to the density matrix, so there
        is no xc kernel on the grid to cache. Instead, cache_xc_kernel returns the reference density
        matrices in place of rho0, and nr_uks_fxc computes the kernel contraction as a
        Hessian-vector product around these densities.
    """
    def __init__(self, functional, max_memory=2000):
        """ Initialise the numerical integration
                functional : Skala functional object from skala.functional.load_functional
                max_memory : Memory available for the grid features (in MB)
        """
        super().__init__(functional, device=torch.device("cpu"))
        self.max_memory = max_memory

    def rsh_and_hybrid_coeff(self, xc_code=None, spin=0):
        """ Skala functionals contain no exact exchange"""
        return 0.0, 0.0, 0.0

    def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=None, verbose=None):
        """ Compute the xc energy and potential for [alpha,beta] density matrices
            Returns:
                ndarray : Number of alpha and beta electrons
                float   : The exchange-correlation energy
                ndarray : The [alpha,beta] exchange-correlation potential
        """
        return super().nr_uks(mol, grids, None, _format_uks_dm(dms), max_memory=(max_memory or self.max_memory))

    def cache_xc_kernel(self, mol, grids, xc_code, mo_coeff, mo_occ, spin=0, max_memory=None):
        """ Build the reference densities that define the xc kernel.
            Returns (dm0, None, None) for compatibility with the PySCF (rho0, vxc, fxc) signature."""
        if(spin == 0):
            dm0 = _format_uks_dm((mo_coeff * mo_occ) @ mo_coeff.T)
        else:
            dm0 = _format_uks_dm([(np.asarray(C) * np.asarray(occ)) @ np.asarray(C).T for C, occ in zip(mo_coeff, mo_occ)])
        return dm0, None, None

    def nr_uks_fxc(self, mol, grids, xc_code, dm0, dms, relativity=0, hermi=0, rho0=None, vxc=None, fxc=None,
                   max_memory=None, verbose=None):
        """ Contract the xc kernel with first-order density matrices dms = [dm1a,dm1b].
                dm0  : Reference [alpha,beta] density matrices (used if rho0 is None)
                dms  : First-order densities with shape (2,nbsf,nbsf) or (2,nset,nbsf,nbsf),
                       or a single (nbsf,nbsf) matrix for a spin-free perturbation
                rho0 : Reference densities from cache_xc_kernel
            Returns:
                ndarray : The kernel contribution to the [alpha,beta] Fock matrices
        """
        if(rho0 is None): rho0 = dm0
        if(rho0 is None):
            raise ValueError("Reference density matrices are required to compute the Skala xc kernel")
        max_memory = max_memory or self.max_memory

        # Reference density is the variable for automatic differentiation
        dm0 = torch.from_numpy(_format_uks_dm(rho0)).requires_grad_()
        # First-order densities as a list of [alpha,beta] pairs (a single 2D matrix is split equally)
        dm1 = np.asarray(dms, dtype=np.float64)
        if(dm1.ndim == 2): dm1 = np.stack((0.5 * dm1, 0.5 * dm1))
        dm1_list = [torch.from_numpy(np.ascontiguousarray(d))
                    for d in dm1.reshape((2,-1)+dm1.shape[-2:]).swapaxes(0,1)]
        v1 = [torch.zeros_like(dm0) for _ in dm1_list]

        def accumulate(vxc):
            # Hessian-vector product through second backward pass. The Skala density features only
            # depend on the symmetric part of the density matrix, so dm1 does not need to be symmetric.
            for k, d in enumerate(dm1_list):
                (hvp,) = torch.autograd.grad(vxc, dm0, d, retain_graph=(k+1 < len(dm1_list)))
                v1[k] += hvp

        if(self._functional_supports_atom_chunking()):
            # Loop over single-atom grid chunks, which is fastest and bounds the memory of the graph
            for features in chunked_features(mol, dm0, grids, features=set(self.func.features), func_deriv=2,
                                             max_memory_in_mb=max_memory, safety_fraction=0.0):
                (vxc_chunk,) = torch.autograd.grad(self.func.get_exc(features), dm0, create_graph=True)
                accumulate(vxc_chunk)
                del vxc_chunk, features
        else:
            accumulate(self(mol, grids, None, dm0, second_order=True, max_memory=max_memory)[2])

        return np.stack([v.numpy() for v in v1], axis=1).reshape(dm1.shape)


def _double_precision_functional(mol, grid, traced):
    """ Rebuild a published Skala functional in double precision.

        The published models are TorchScript archives with single precision hard-coded, which gives
        noise of around 1e-8 Eh in the energy and stops orbital optimisation at gradients of around 1e-5.
        Here the network is instead constructed from the Python implementation in the skala package
        using the published weights, and then converted to double precision.

        The network dimensions are read from the published weights, which are loaded strictly. The
        rebuilt network is then checked against the published model (both in single precision) for a
        guess density on the grid of this molecule. An exception is raised if anything does not match.
    """
    from pyscf import scf
    from skala.functional.model import SkalaFunctional

    weights = {key: value.clone() for key, value in traced._traced_model.state_dict().items()}
    layer0 = "non_local_layers.0."
    num_non_local = len({key.split(".")[1] for key in weights if key.startswith("non_local_layers.")})
    num_output    = sum(key.startswith("output_model.") and key.endswith(".weight") for key in weights)
    functional = SkalaFunctional(
        lmax                 = sum(key.startswith(layer0 + "coarse_linear.weight_") for key in weights) - 1,
        num_mid_layers       = num_non_local + num_output - 1,
        num_non_local_layers = num_non_local,
        non_local_hidden_nf  = weights[layer0 + "pre_down_layer.0.weight"].shape[0],
        correlation          = max(int(key.rsplit("_", 1)[1]) for key in weights
                                   if key.startswith(layer0 + "symmetric_product.contractions.0.u_matrix_")))
    functional.load_state_dict(weights, strict=True)
    functional.eval()
    for param in functional.parameters():
        param.requires_grad_(False)

    # Check that the rebuilt network reproduces the published model before changing the precision
    dm = scf.hf.init_guess_by_minao(mol)
    exc_ref, exc_new = (QuantelSkalaNumInt(func, max_memory=mol.max_memory).nr_uks(mol, grid, None, dm)[1]
                        for func in (traced, functional))
    if(not abs(exc_new - exc_ref) <= 1e-6 * abs(exc_ref)):
        raise RuntimeError(f"rebuilt network gives Exc = {exc_new:.10f} Eh, but the published model gives {exc_ref:.10f} Eh")

    return functional.double()


def setup_skala(mol, xc, dispersion=True, double=True):
    """ Initialise the numerical integration for a Skala functional
            mol        : PySCF molecule
            xc         : Name of the Skala functional, e.g. 'skala-1.1'
            dispersion : Include the D3 dispersion correction that the functional was trained with
            double     : Evaluate the functional in double precision. If False, or if the double precision
                         network cannot be built, the published single precision model is used.
        Returns:
            QuantelSkalaNumInt : The numerical integration object
            UnsortableGrids    : The integration grid
            float              : The dispersion energy
    """
    # Load the functional (model weights are downloaded and cached the first time this is called)
    traced = load_functional(xc.strip())
    if(isinstance(traced, str)):
        raise ValueError(f"'{xc}' is not a Skala functional")

    # Skala requires the grid points to stay ordered by atom, without any padding
    grid = UnsortableGrids(mol)
    grid.alignment = 1
    grid.build(mol, sort_grids=False)

    functional = traced
    if(double):
        try:
            functional = _double_precision_functional(mol, grid, traced)
        except Exception as err:
            warnings.warn(f"Could not build '{xc.strip()}' in double precision ({type(err).__name__}: {err}). "
                          "Using the published single precision model, for which orbital optimisation "
                          "cannot converge gradients below around 1e-5.")
    ni = QuantelSkalaNumInt(functional, max_memory=mol.max_memory)

    # Dispersion correction is a constant for fixed geometry
    edisp = 0.0
    d3 = traced.get_d3_settings()
    if(dispersion and (d3 is not None)):
        from dftd3.pyscf import DFTD3Dispersion
        edisp = float(DFTD3Dispersion(mol, d3).kernel()[0])

    return ni, grid, edisp
