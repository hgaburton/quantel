# QuantEl

A library for performing state-specific electronic structure and testing new methods.

Any questions should be directed to Hugh Burton (hgaburton[@]gmail.com)
   
## Installation Instructions <a name="install">

### Prerequisites

QuantEl requires a number of external libraries. 
Most of these can be easily installed using a conda environment. 
The C++ dependencies (`fmt`, `libint2`, and `armadillo`) are fetched and set up automatically by CMake.

### Option A — conda package (recommended)

Build and install quantel as a conda package into your base or target environment:
```
conda build conda-recipe/
conda install --use-local quantel
```
This handles all C++ and Python dependencies automatically.

### Option B — development install

#### 1. Create the conda environment
```
conda env create -f environment.yml
conda activate quantel
```
This installs all required build tools (`cmake`, `pybind11`, `boost`, `eigen`, `llvm-openmp`)
and Python packages (`numpy`, `scipy`, `h5py`, `pandas`, `pyscf`, etc.).

#### 2. PyGNME
The nonorthogonal matrix elements in QuantEl require `pygnme`. Install it after the
conda environment is active (the `--no-build-isolation` flag is required so the build
can find the conda-installed numpy headers):
```
pip install --no-build-isolation git+https://github.com/hgaburton/pygnme.git
```

#### 3. Build the C++ extension
All C++ dependencies (`fmt`, `libint2`, `armadillo`) are provided by the conda environment.
```
mkdir build && cd build
cmake ../
make -j4 install
cd ../
```

#### 4. Add to your Python path
```
export PYTHONPATH=~/PATH/TO/QUANTEL:$PYTHONPATH
```

### Linux note — OpenBLAS and OpenMP

On Linux, OpenBLAS (the default conda BLAS) is compiled with pthreads, which conflicts
with quantel's OpenMP parallelism and produces a runtime warning. The `environment.yml`
sets `OPENBLAS_NUM_THREADS=1` automatically when the environment is created. If you
already have the environment, apply it manually:
```
conda env config vars set OPENBLAS_NUM_THREADS=1 -n quantel
conda activate quantel
```

### Optional — Skala neural functional

The [Skala](https://github.com/microsoft/skala) neural exchange-correlation functional can be used
for Kohn–Sham calculations with the PySCF integral interface (e.g. CSF-ROKS) by setting
`xc_functional skala-1.1` in the input file, or `PySCFIntegrals(mol, xc='skala-1.1')` in a script
(see `examples/test_roks_skala.py`). This requires the `skala` package and PyTorch, which are not
installed by default:
```
conda install -c conda-forge skala
```
On macOS, avoid installing PyTorch with `pip`: the PyPI wheels bundle their own copy of the OpenMP
runtime, which clashes with the one loaded by quantel (`OMP: Error #15`).

The model weights are downloaded and cached the first time the functional is used. The D3 dispersion
correction that Skala was trained with is included in the energy by default, and can be turned off
with `dispersion false` (or `PySCFIntegrals(..., dispersion=False)`).

The published Skala models are hard-coded to single precision, which gives noise of around 1e-8 Eh
in the energy and stops orbital optimisation at a gradient of around 1e-5. By default, quantel
therefore rebuilds the network from the Python implementation in the `skala` package with the
published weights and evaluates it in double precision. This changes the energy by around 1e-8 Eh
and is 1.3–1.5 times slower per evaluation, but allows the default convergence thresholds to be
used. The rebuilt network is checked against the published model when the integrals are set up
(this takes a few seconds), and quantel falls back to the published model with a warning if it
does not match or is not available (e.g. for `skala-1.0`).

The published single precision model can be requested with `skala_double false` (or
`PySCFIntegrals(..., skala_double=False)`). In that case, use a convergence threshold of 5e-5 or
looser and compute the Hessian index with analytic Hessian-vector products,
`get_davidson_hessian_index(approx_hess=False)`, since the Davidson solver does not converge with
the default finite-difference products in single precision.
