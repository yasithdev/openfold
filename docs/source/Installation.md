# Setting Up OpenFold 

In this guide, we will OpenFold and its dependencies.

**Pre-requisites**

Install [pixi](https://pixi.sh), which resolves the conda and PyPI dependencies for
Linux and macOS from `pixi.toml`. CUDA 12 is required for GPU use.

## Instructions
:::

### Installation:
1. Clone the repository, e.g. `git clone https://github.com/aqlaboratory/openfold.git`
1. From the `openfold` repo, install an environment:
    - GPU (Linux): `pixi install -e cuda`, then prefix commands with `pixi run -e cuda`
    - CPU/MPS (macOS, or Linux without a GPU): `pixi install`, then `pixi run`
1. Fetch folding resources and test data: `pixi run resources`
1. Download parameters. We recommend using a destination as `openfold/resources` as our unittests will look for the weights there.
	-  For AlphaFold2 weights, use 
		> ./scripts/download_alphafold_params.sh <dest>
	 - For OpenFold weights, use : 
		>  ./scripts/download_openfold_params.sh <dest>
	 - For OpenFold SoloSeq weights, use: 
		> ./scripts/download_openfold_soloseq_params.sh <dest>

### Attention kernel and nvcc

Installing does not compile the fused attention kernel, so nvcc is not needed to
install. It is built on first use, which needs nvcc and ninja on that machine.
Pre-build it to keep that cost out of your first run, and to stop concurrent ranks
racing to build it:

```
TORCH_EXTENSIONS_DIR=/path/to/writable/dir pixi run build-kernels
```

### Checking your build with unit tests: 

To test your installation, you can run OpenFold unit tests. Make sure that the OpenFold and AlphaFold parameters have been downloaded, and that they are located (or symlinked) in the directory `openfold/resources` 

Run with the following script:
> scripts/run_unit_tests.sh

The script is a thin wrapper around Python's `unittest` suite, and recognizes `unittest` arguments. E.g., to run a specific test verbosely:

> scripts/run_unit_tests.sh -v tests.test_model

**Alphafold Comparison tests:**
Certain tests perform equivalence comparisons with the AlphaFold implementation. Instructions to run this level of tests requires an environment with both AlphaFold 2.0.1 and OpenFold installed, and is not covered in this guide. These tests are skipped by default if no installation of AlphaFold is found. 

## Environment specific modifications 

### MPI
To use OpenFold with MPI support, you will need to add the package [`mpi4py`](https://pypi.org/project/mpi4py/). This can be done with pip in your OpenFold environment, e.g. `$ pip install mpi4py`. 

### cuEquivariance
cuEquivariance can be installed from pip: `$ pip install cuequivariance_ops_torch_cu13 cuequivariance_torch` (on CUDA13) or `$ pip install cuequivariance_ops_torch_cu12 cuequivariance_torch` (on CUDA12) 

### Install OpenFold parameters without aws
If you don't have access to `aws` on your system, you can use a different download source:

- HuggingFace (requires `git-lts`):	`scripts/download_openfold_params_huggingface.sh`
- Google Drive: `scripts/download_openfold_params_gdrive.sh`

### Docker setup

A [`Dockerfile`](https://github.com/aqlaboratory/openfold/blob/main/Dockerfile) is provided to build an OpenFold Docker image. Additional notes for setting up a docker container for OpenFold and running inference can be found [here](original_readme.md#building-and-using-the-docker-container).
