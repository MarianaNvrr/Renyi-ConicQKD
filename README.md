# **Finite-size Quantum Key Distribution Rates from Rényi Entropies Using Conic Optimization**

This repository contains the code used to reproduce the results presented in *Finite-size Quantum Key Distribution Rates from Rényi Entropies Using Conic Optimization* ([arXiv:2511.10584 ](https://arxiv.org/abs/2511.10584)).

The files starting with `Instance` include the main functions to compute the key rates for their respective protocols, while `Utils_data` provides the datasets required to reproduce the figures and numerical results for the parameter settings specified in the manuscript.

The file `qics_dmcv.py` provides the code for the benchmark of our cones with the ones implemented in [QICS](https://github.com/kerry-he/qics). 

To run the `Instance` codes we recommend cloning this repository, open [Julia](https://docs.julialang.org/en/v1/manual/getting-started/) from the repository directory and enter the package manager by typing `]`. Then activate and instantiate the local environment:

```julia
pkg> activate .
pkg> instantiate
```

The `instantiate` command installs all dependencies recorded in `Project.toml` and `Manifest.toml`, including the [`ConicQKD.jl`](https://github.com/araujoms/ConicQKD.jl) package.