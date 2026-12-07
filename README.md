# LISA stochastic-component separation

This repository contains the Python modules developed for the analysis presented in:

 *Biases in the Separation of the Stochastic Gravitational-Wave Components at LISA: Source Resolvability Makes the Templates Interdependent*, Marco Finetti, Nikolaos Karnesis and Germano Nardini.

## Scientific motivation

The Laser Interferometer Space Antenna (LISA) will observe a superposition of individually resolvable gravitational-wave (GW) sources, unresolved astrophysical signals, possible cosmological stochastic signals and instrumental noise. Standard forecasts of stochastic-component separation typically model the astrophysical contribution using templates derived independently of the cosmological signal.

The aim of this work is to investigate the limitations of this assumption. A sufficiently loud cosmological signal raises the stochastic floor against which individual binaries are resolved, reducing their signal-to-noise ratios (SNRs). Binaries that would otherwise be resolvable can consequently remain in the data, modifying the spectral shape of the unresolved astrophysical signal and potentially biasing the reconstruction of the stochastic components.

We investigate this effect using a population of Galactic binaries from the LISA Data Challenge (LDC2a, *Sangria*) catalogue and cosmological signals with log-normal or flat energy-density spectra. The paper shows that the resulting biases can exceed the statistical reconstruction uncertainties, particularly for cosmological signals peaked near the knee of the Galactic stochastic signal.

## Analysis workflow

The code provides tools for the following stages of the analysis:

1. **Data generation:** simulate frequency-domain LISA TDI (A, E, T) data from Galactic binary catalogues using `gwg` and `FastGB`. Large catalogues can be processed in subsets and subsequently merged.
2. **Iterative bright-source subtraction (IBSS):** estimate the stochastic floor and iteratively subtract binaries above a prescribed SNR threshold. The baseline configuration adopts a four-year observation time, an SNR threshold of 7 and a running-median window of 2000 frequency bins. IBSS is used as a computationally efficient proxy for a global fit, assuming perfect subtraction of sources classified as resolvable.
3. **Construction of reference and realistic data sets:** in the reference case, source resolvability is assessed without the cosmological contribution; in the realistic case, its PSD is included in the stochastic floor used for subtraction. The residual binary signals are then combined with realizations of the instrumental and cosmological components for parameter reconstruction. Sharing these realizations between the two cases isolates the effect of changes in source resolvability.
4. **Bayesian parameter reconstruction:** use the A-channel periodogram and the parallel-tempering ensemble sampler implemented in `Eryn` to reconstruct the stochastic components. The joint log-normal model includes two instrumental, six astrophysical and three cosmological parameters.
5. **Bias quantification and visualization:** compare posterior distributions, quantify shifts in reconstructed parameters, investigate the reduction in the number of resolved binaries, and visualize the results across cosmological injection parameters.

## Repository structure

| Module | Description |
| --- | --- |
| `gen_data_from_cats.py` | Generates frequency-domain LISA TDI data from LDC source catalogues using `gwg` and `FastGB`. Supports catalogue slicing and saves the generated data and source catalogues in HDF5 format. |
| `run_icloop_marco.py` | Runs iterative bright-source subtraction with or without a cosmological contribution to the stochastic floor. Supports scans over log-normal and flat cosmological spectra and saves resolved-source catalogues, residual TDI data and estimated spectra. |
| `helper.py` | Shared utilities for file management, injection-parameter extraction, TDI and MCMC data loading, Gaussian realizations, frequency subsampling, maximum-likelihood estimates and statistical diagnostics. |
| `detector_sensitivities.py` | Semi-analytical peak-integrated sensitivity curves (PISCs) for LISA, DECIGO and BBO. |
| `GW_templates.py` | Instrumental-noise, astrophysical and cosmological spectral models, LISA response functions, conversions between TDI spectral quantities, strain and GW energy density, and vectorized model evaluations. |
| `likelihoods.py` | Scalar and vectorized Wishart log-likelihood implementations for frequency-domain spectral inference, with auxiliary statistical functions. |
| `inferyn.py` | Cosmological-parameter inference with `Eryn`, holding the estimated instrumental and astrophysical stochastic spectrum fixed. |
| `inferyn_allPars.py` | Joint Bayesian inference of the instrumental, astrophysical and cosmological parameters for the log-normal model, including paired reference and realistic analyses and optional logarithmic frequency subsampling. |
| `distances.py` | Compares posterior distributions using standardized mean differences, Wasserstein and Jensen–Shannon distances, Kullback–Leibler divergence and a covariance-based Mahalanobis measure. Supports batch analysis of cosmological injections. |
| `catalogsLength.py` | Counts resolved binaries in the output catalogues and computes the absolute and relative reduction in their number with respect to the reference case. |
| `manage_catalogues.py` | Extracts, counts, filters and merges source catalogues and their associated TDI data, and checks for duplicate sources. |
| `plotGW.py` | Visualization of spectral models, residual spectra, resolved binary populations, MCMC chains, posterior distributions, reconstructed signals and bias maps across cosmological parameter scans. |

## Dependencies and input data

The main external scientific packages used by the modules are:

- `gwg`, the LISA Data Challenge software (`ldc`, including `FastGB`) and `lisaconstants` for data generation, detector modelling and source subtraction;
- `eryn` for Bayesian inference;
- `numpy`, `scipy`, `pandas`, `xarray` and `tqdm` for numerical calculations and data processing;
- `matplotlib`, `seaborn`, `corner` and `chainconsumer` for visualization.

The analysis requires the relevant LDC2a (*Sangria*) source catalogue in HDF5 format. The paper uses the detached Galactic binary population. To start from an existing set of residual data or MCMC chains instead, the corresponding HDF5 or NumPy files can be loaded using the provided utilities.

## Running the analysis

The main scripts can be run directly or their functions imported into a Python session. A typical analysis starts with `gen_data_from_cats.py` (and, if needed, `manage_catalogues.py`), followed by `run_icloop_marco.py` and `inferyn_allPars.py`. The resulting catalogues and posterior chains can then be analyzed using `catalogsLength.py`, `distances.py` and `plotGW.py`.

Before running the scripts, adjust the input and output paths, catalogue selections, injection grids and sampler settings to match your local environment and the intended analysis. Several scripts support selecting individual parameter-grid points through command-line arguments, allowing separate runs to be distributed across computing jobs.

**Reproducibility note:** the modules are research scripts rather than a standalone automated pipeline. The current inference drivers implement the log-normal cosmological model; reproducing the flat-spectrum inference in the paper requires adapting the cosmological template, parameter vector, priors and downstream posterior-analysis routines. The flat-spectrum subtraction scan is already supported. Dependency versions, random seeds and run configurations should be recorded for reproducible numerical runs.

## Citation

If you use this code in your research, please cite the paper referenced above and the relevant software and data references listed therein.
