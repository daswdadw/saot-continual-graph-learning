# DGL CUDA compatibility on AutoDL

The original sources use legacy DGL. Current Blackwell GPUs require recent CUDA-enabled PyTorch. Do not replace the working PyTorch with the authors' torch 1.x binaries.

`adapters/install_dependencies.py` checks actual official PyG/DGL wheel indexes. If a matching DGL wheel does not exist, it stops instead of installing an incompatible CPU or old-CUDA wheel.

For the existing Blackwell environment, DGL may need compilation from source. The following commands build DGL 1.1.3 against the installed CUDA toolkit without GraphBolt. They must run on AutoDL. Source/toolchain compatibility is not yet runtime verified.

```bash
cd /root/saot-continual-graph-learning/official_reproduction
nvcc --version
cmake --version
git clone --branch v1.1.3 --depth 1 --recurse-submodules https://github.com/dmlc/dgl.git dgl_build_source
cd dgl_build_source
mkdir -p build
cd build
cmake .. -DUSE_CUDA=ON -DBUILD_TORCH=OFF -DUSE_OPENMP=ON -DUSE_AVX=ON
cmake --build . -j 8
cd ../python
python -m pip install . --no-deps
cd /root/saot-continual-graph-learning/official_reproduction
python adapters/acceptance.py
```

If the instance image does not include `nvcc` or CMake, install the matching CUDA development toolkit/build tools before building. A successful compile alone is insufficient: `acceptance.py` must pass `dgl_cuda`, `pyg_cuda`, `pyg_sparse`, and `ot` probes.

The tested-hardware configuration in the SAOT paper is L40S 48 GB. L40S, RTX 4090 or A100 can use older CUDA wheel combinations more easily than Blackwell. Hardware selection does not by itself verify the dependency stack or implementation.
