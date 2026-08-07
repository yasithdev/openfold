#!/bin/bash
set -e

# Download folding resources
wget -N --no-check-certificate -P openfold/resources \
    https://git.scicore.unibas.ch/schwede/openstructure/-/raw/7102c63615b64735c4941278d92b554ec94415f8/modules/mol/alg/src/stereo_chemical_props.txt

# Certain tests need access to this file (ln -r is GNU-only, so use an absolute path)
mkdir -p tests/test_data/alphafold/common
ln -sf "$PWD/openfold/resources/stereo_chemical_props.txt" tests/test_data/alphafold/common/

# Decompress test data
gunzip -c tests/test_data/sample_feats.pickle.gz > tests/test_data/sample_feats.pickle

# Under pixi the package is already installed (editable) from the manifest;
# reinstalling here would shadow it with a copy.
python -c "import openfold" 2>/dev/null || pip install --no-build-isolation .

# The DeepSpeed Evoformer attention kernel needs CUTLASS to build; it is CUDA-only.
if [[ "$(uname)" != "Darwin" ]]; then
    echo "Download CUTLASS, required for Deepspeed Evoformer attention kernel"
    [[ -d cutlass ]] || git clone https://github.com/NVIDIA/cutlass --branch v3.6.0 --depth 1
    CUTLASS_PATH="$PWD/cutlass"
fi

# KMP_AFFINITY fixes a worker assignment issue during data loading. `conda env config
# vars` is conda-only; under micromamba (or any other launcher) export these yourself.
if command -v conda &> /dev/null; then
    [[ -n "${CUTLASS_PATH:-}" ]] && conda env config vars set CUTLASS_PATH="$CUTLASS_PATH"
    conda env config vars set KMP_AFFINITY=none
else
    echo "conda not found — add these to your environment yourself:"
    [[ -n "${CUTLASS_PATH:-}" ]] && echo "  export CUTLASS_PATH=$CUTLASS_PATH"
    echo "  export KMP_AFFINITY=none"
fi

export LIBRARY_PATH=$CONDA_PREFIX/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
