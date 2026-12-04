# Accelerated Programming EXamples Generator (APEX-Generator)

Generated and additional manually implemented examples can be found in the [APEX main repository](https://github.com/SebastianKuckuk/apex).

## Prerequisites

Requires the following Python packages
* `sympy` for constructing pseudo-ASTs

Setup in a Conda environment can be done as follows
```bash
conda create -c conda-forge -n apex -y
conda activate apex
conda install sympy -y
```

Benchmarking and plotting have moved to the [APEX-Bench repository](https://github.com/SebastianKuckuk/apex-bench), which also handles codes that are not generated.

## Usage

```bash
cd src
# general pattern: python generate.py machine app backend
python generate.py nvidia.alex.a40 stream base
# general pattern: python compile.py machine app backend parallel
python compile.py nvidia.alex.a40 stream base true
# general pattern: python execute.py machine app backend
python execute.py nvidia.alex.a40 stream base
```

Alternatively, the `gce` script (**g**enerate, **c**ompile, **e**xecute) can be used

```bash
# general pattern: python gce.py machine app backend parallel
python gce.py nvidia.alex.a40 stream base true
```
