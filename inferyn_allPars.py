"""
Perform joint Bayesian inference of the instrumental, astrophysical
and cosmological stochastic components of LISA data using the Eryn
MCMC sampler with parallel tempering. Unlike inferyn.py, this script
simultaneously reconstructs all eleven parameters describing the
instrumental noise, the unresolved Galactic binary signal and the
log-normal cosmological spectrum. The reference and realistic data
sets are analyzed using the same realization of the instrumental
and cosmological components to isolate the bias induced by changes
in source resolvability. The script supports logarithmic frequency
subsampling and stores the simulated data and posterior chains in
NumPy or HDF5 format.
"""
from numpy import log, log10
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from glob import glob
from GW_templates import *
from utilities import *
import ldc.io.hdf5 as h5io
from ldc.lisa.noise import get_noise_model
import gc

from eryn import ensemble
from eryn.ensemble import EnsembleSampler
from eryn.backends import HDFBackend
from eryn.prior import ProbDistContainer, uniform_dist, log_uniform
from eryn.state import State
from eryn.utils import SearchConvergeStopping
from eryn.backends import HDFBackend

from chainconsumer import Chain, ChainConsumer, ChainConfig, PlotConfig
from chainconsumer.truth import Truth

from GW_templates import *
from likelihoods import *

# default parameters
# LISA
Sa = log10((3e-15)**2)  # acceleration noise
Si = log10((15e-12)**2) # optical path noise
# foreground
log_A_fg = -41.0        # log10 of amplitude
tilt     = 2.           # slope
alpha    = 5.           # smoothness, aka exponential cutoff shape
log_fr1  = -2.6         # log10 of first roll-off freq
log_fr2  = -2.8         # log10 of second roll-off
log_kn   = -3.5         # log10 of knee freq
# combined
p0 = [Sa,Si,log_A_fg,tilt,alpha,log_fr1,log_fr2,log_kn]

# ErynSampler default settings
# Sampler settings
nwalkers = 22

# Number of samples, temps, walkers are to be adjusted, those numbers are small for testing... 
nsteps = int(1e4) # per walker so in the end you will have nsteps x nwalkers samples
burn   = 0    # int(nsteps/3) # burn-in samples, run those and do not keep them
ntemps = 3    # number of temperatures, see eryn documentation
stop   = SearchConvergeStopping(diff=10, verbose=True,n_iters=100) # stopping criterion
stop_i = 100   # evaluate stopping criterion every stop_i
sampler_args = pd.Series({
    'nwalkers': nwalkers,
    'nsteps'  : nsteps,
    'burn'    : burn,
    'ntemps'  : ntemps,
    'stop'    : stop,
    'stopping_iterations': stop_i,
    })
# data sub-sampling
log_indices_num = int(1e4)  # default value to speed up inference. Call infere with log_indices_num=None to suppress.


### --- inferece: GW-parameters-dependent ---
def infere_from_GWpars(file,
    BG_pars,
    sampler_args=sampler_args,
    noise_noFG=None,
    log_indices_num=log_indices_num,
    fmin=3e-5,fmax=1e-2,
    dt=15,TAG='',
    save='backend',
    save_noise=True,
    ):
    # import file
    file_path = Path(file)
    file_in   = file_path.stem
    file_out  = file_in.replace('filtered',save)
    # background parameters
    A_bg, rho, fp = BG_pars[['A','rho','fp']]
    p0_bg         = p0 + log10(BG_pars).to_list()

    # extract foreground and generate noise
    df, f, An, A = generate_noise_from_file(file,addSGW=BG_pars,noise_noFG=noise_noFG,dt=dt)[['df','f','An','A']]

    # select frequency window
    if log_indices_num:
        print(f"Data log-sampled: {len(f)} → {log_indices_num} indices")
        inds = log_indices(f,start=fmin,stop=fmax,num=log_indices_num)
    else:
        inds  = np.where((f>fmin) & (f<fmax))[0]
    fr   = f[inds]
    data = 2*df*abs(A[inds])**2
    lisa = get_noise_model('SciRDv1', fr)
    # save noise (in frequency window)
    if save_noise:
        file_noise = file_in.replace('filtered','noise').replace("_noBG","")
        np.save(noise_dir/f"{file_noise}{TAG}.npy", [f,An,A]) #[fr,An[inds],A[inds]])
        print(f"\nNoise {file_noise}{TAG} saved to\n{str(noise_dir)}")

    # --- INFERENCE ----------------------------------------------------------------
    # extract sampler parameters
    nwalkers, nsteps = sampler_args[['nwalkers','nsteps']]
    ntemps = int(sampler_args.get('ntemps',1))      # defaults to 1. Eryn doesn't like numpy int types
    burn   = sampler_args.get('burn',int(nsteps/3)) # defaults to nsteps/3
    stop   = sampler_args.get('stop',None)
    stop_i = sampler_args.get('stopping_iterations',30)
    # dictionary of parallel tempering settings
    tempering_settings=dict(ntemps=ntemps)

    # model
    Sn_model = noise_model(fr) # LISA noise
    S_fit = lambda p: Sn_model(p[:,:2]) \
        + foreground_2d(fr, p[:,2], p[:,3], p[:,4], p[:,5], p[:,6], p[:,7]) \
        + omega_2d(fr, 10**p[:,8], 10**p[:,9], 10**p[:,10])*omega2aet(fr,lisa)
    # define likelikehood
    lfunc = loglike([data], fr, noise=S_fit) # An = noise LISA+SGWB
    
    # Set up prior bounds for the three parameters
    priors_in = {
            0: uniform_dist(Sa-.5, Sa+.5),   # acceleration noise
            1: uniform_dist(Si-.5, Si+.5),   # optical path noise
            2: uniform_dist(-42.,-40.),      # amplitude
            3: uniform_dist(1.,3.),          # tilt
            4: uniform_dist(.5,10),          # smoothness
            5: uniform_dist(-3,-2.3),        # first roll-off frequency
            6: uniform_dist(-3.5,-2),        # second roll-off frequency
            7: uniform_dist(-5,-2),          # knee
            8: uniform_dist(log10(A_bg)-1,log10(A_bg)+1),  # A_bg
            9: uniform_dist(log10(rho)-1,log10(rho)+1),    # rho
            10: uniform_dist(log10(fp)-1,log10(fp)+1),     # fp
            }
    priors = ProbDistContainer(priors_in)
    ndims  = len(priors_in)

    # Create a backend file (HDF5) to store chain and state
    backend =  HDFBackend(back_dir/f'{file_out}{TAG}.h5') if save=='backend' else None

    ensemble = EnsembleSampler(
                nwalkers,
                ndims,
                lfunc.wishart,
                priors,
                tempering_kwargs=tempering_settings,
                stopping_fn=stop,
                stopping_iterations=stop_i,
                backend=backend,
                args=None,
                vectorize=True,
                    )
    # Draw from prior for initializing each walker - note the shape
    # p0_per_walker = priors.rvs(size=(ntemps, nwalkers))
    # Or alternatively, draw from close the true value to make things easier
    sigmas = np.array([p.max_val-p.min_val for p in priors_in.values()])
    p0_per_walker = np.random.normal(p0_bg, sigmas*1e-2, size=(ntemps, nwalkers, ndims))

    # Compute llh at initial values
    llh0 = lfunc.wishart(p0_per_walker.reshape(nwalkers*ntemps, ndims)).reshape((ntemps, nwalkers))
    # Set up initial MCMC state
    state = State(p0_per_walker, log_like=llh0,)
    # Run the MCMC
    ensemble.run_mcmc(state, nsteps, burn=burn, progress=True)

    # extract and save chain
    if save!='backend':
        chain = np.moveaxis(ensemble.get_chain()['model_0'].squeeze(),-1,0) # bring parameter axis in front
        np.save(chain_dir+f'{file_out}{TAG}.npy',chain)
        print(f"\nChain {file_out}{TAG} saved to {chain_dir}\n")
        del chain

    del data, A, lfunc, ensemble
    gc.collect()
    return An

### --- inferece: run both w/ and w/o GW pre-injection ---
def infere(file,file_noBG='auto',
    sampler_args=sampler_args,
    dt=15,
    log_indices_num=log_indices_num,
    run=['noBG','BG'],
    ):
    '''Run inference on filtered data, maintaining the same noise
    between the files with and without BG.
    '''
    # import file
    file = str(file)
    file_path  = Path(file)
    file_in    = file_path.stem

    print("".center(80,":"))
    print(f"Running inference on {file_in}")
    print("".center(80,":"))

    # extract SGWB parameters
    BG_pars = get_BG_pars(file)

    # ------------ no BG file -----------------
    match file_noBG:
        case 'auto':
            file_noBG = glob(file.split('fp_')[0]+'noBG*')[0]
            print(f"\nFound 'no BG' file {Path(file_noBG).stem}")
        case str():
            print(f"\nAttempting to use 'no BG' file {file_noBG}")
        case _:
            print(f"\nMissing no BG file.")
            return
    
    # run inference on file w/o BG
    if 'noBG' in run:
        noise_noFG = infere_from_GWpars(file_noBG,BG_pars,log_indices_num=log_indices_num,
            TAG="_"+"".join(file_in.partition('fp_')[1:]))
    # attempt to get noise from file w/o BG if already present
    else:
        tag        = "".join(file_in.partition('fp_')[1:])
        file_noise = [f for f in noise_dir.glob(f"noise_{tag}*") if "_lte" not in str(f)][0]
        noise_noFG = np.load(file_noise)[1]
        print(f"\nLoaded noise {file_noise.stem}\n  from {str(file_noise.parent)}")

    # run inference on file w/ BG
    if 'BG' in run:
        infere_from_GWpars(file,BG_pars,noise_noFG=noise_noFG,log_indices_num=log_indices_num,save_noise=False)

    print(f"\n✅ Inference of {file_in} completed!\n\n\n")


# main
if __name__=="__main__":
    # file_path = '/media/marco/TrekStor/LISA_data/sangriav2/resolved/scan2/'
    # file_path = '/home/marco/LISA_data/sangriav2/resolved/'
    file_path = Path('/home/mfinetti@UA.PT/LISA/LISA_data/sangriav2/resolved/scan_no_extra_smooth/')
    # inf_path  = file_path+'infAllPars/'
    noise_dir = file_path/'noises/'
    back_dir  = file_path/'backends/'
    noise_dir.mkdir(parents=True, exist_ok=True)      # make dir if doesn't exist
    back_dir.mkdir(parents=True, exist_ok=True)       # make dir if doesn't exist
    # file_name = 'filtered_SNRthr_True'
    # file      = file_path + file_name

    ## infere single file
    # file     = next(file_path.glob('filtered*'))
    # # # file_noBG = 'auto' # file_path + 'filtered_SNRthr_True_noBG.h5'
    # infere(file,
    #     # file_noBG=file_noBG,
    #     log_indices_num=None
    #     )

    # ## temp infere only w/ pre-injection
    # BG_pars = get_BG_pars(file)
    # infere_from_GWpars(file,BG_pars,log_indices_num=log_indices_num)
    # print(f"\n✅ Inference completed!\n\n\n")
    
    # list of files 
    files = list(file_path.glob('*rho_0.1*'))
    files.sort()

    # get index
    import argparse
    parser = argparse.ArgumentParser(description="Run inference on a (set of) .h5 files.")
    parser.add_argument("--idx", required=False, default=None, type=int, help="SGWB list index (1-counting, defaults to None)")
    args = parser.parse_args()
    idx = args.idx

    # run
    for i, file in enumerate(files,start=1):
        if idx is not None and idx!=i:          # if --idx parameter is provided, run just the corresponding file
            continue
        print(f"Running file # {i if idx is None else idx}")
        # infere(file)
        infere(file,run=['BG'],log_indices_num=None)
