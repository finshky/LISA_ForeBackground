"""
Perform Bayesian inference of the cosmological stochastic signal
parameters using the Eryn MCMC sampler, assuming a fixed spectral
estimate of the instrumental and astrophysical stochastic components.
The script reconstructs the amplitude, width and peak frequency of
a log-normal cosmological spectrum within a frequency window around
the injection. Inference is performed on both the reference and
realistic data sets, using the same realization of the instrumental
and cosmological components to isolate the impact of changes in
Galactic binary resolvability. The simulated data and resulting MCMC
chains are saved for subsequent analysis.
"""
from numpy import log, log10
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
from glob import glob
from GW_templates import *
import ldc.io.hdf5 as h5io
from ldc.lisa.noise import get_noise_model
import gc

from eryn import ensemble
from eryn.ensemble import EnsembleSampler
from eryn.backends import HDFBackend
from eryn.prior import ProbDistContainer, uniform_dist, log_uniform
from eryn.state import State

from chainconsumer import Chain, ChainConsumer, ChainConfig, PlotConfig
from chainconsumer.truth import Truth

# define log likelihood class
class loglike():
    def __init__(self, data, fvec, nseg=1, whiten=False, noise=None, infs=-1e300, ):
        self._D2  = np.array(data)
        self._f   = fvec
        self._inf = infs
        self._Sn  = noise
        self._nch = len(data)
        self.kseg = nseg
        self.const = np.sum((self.kseg - self._nch) * log(self._D2).real)
        self.const += np.sum((self.kseg - self._nch) * self._nch * log(self.kseg))
        self.yy = 2.0*self.kseg*self._D2/self._Sn if whiten else 2.0*self.kseg*self._D2
    
    def take_care_numerics(self, A):
        """ Utility function to take care of large values or nans
        """
        return np.nan_to_num(A, copy=True, nan=self._inf, posinf=self._inf, neginf=self._inf)

    def wishart(self, theta):
        """The Wishart likelihood.
        """                  
        Sn = self._Sn(theta)
        L = - np.sum( self.kseg*( self._D2/Sn + self._nch*log(Sn)), axis=1 ).real
        # L_E
        return self.take_care_numerics(L + self.const)

# extract GW parameters from file name
def getSGW_pars(file,printSGW=True):
    '''Extract GW parameters from file name.
    1. Attempts to extract parameters in the string format
        A_1e-9_rho_0.01_fp_3e-03
        where the order of quantities and number format don't matter.
    2. If 1. fails, attempts to take get values of A_bg, rho, fp from memory.
    3. If 2. fails, sets to default values 
    
    Returns
    -------
    pandas.Series({"A":_,"rho":_,"fp":_})
    '''
    try:
        # raise Exception
        file_split = Path(file).stem.split('_')
        BG_pars = {l:eval(file_split[file_split.index(l)+1]) for l in ["A","rho","fp"]}
        if printSGW:
            print(f"SGW data from file name:\n{BG_pars}")
    except:
        try:
            BG_pars = {"A":A_bg, "rho": rho, "fp": fp}
            if printSGW:
                print(f"SGW data defined from memory (A_bg, rho, f):\n{BG_pars}")
        except:
            BG_pars = {"A":1e-9, "rho": 1e-2, "fp": 3e-3}
            if printSGW:
                print(f"SGW data manually defined:\n{BG_pars}")
    return pd.Series(BG_pars)

# Parameter names
parLabels = [r'$\log_{10}A$', r'$\log_{10}\rho$', r'$\log_{10}f_p$']

# ErynSampler default settings
# Sampler settings
nwalkers = 10
ndims    = 3  # 3 parameters: A, fp, ρ

# Number of samples, temps, walkers are to be adjusted, those numbers are small for testing... 
nsteps = 3000 # per walker so in the end you will have nsteps x nwalkers samples
burn   = 0    # int(nsteps/3) # burn-in samples, run those and do not keep them
ntemps = 3    # number of temperatures, see eryn documentation
sampler_args = pd.Series({
    'nwalkers': nwalkers,
    'ndims'   : ndims,
    'nsteps'  : nsteps,
    'burn'    : burn,
    'ntemps'  : ntemps
    })

### --- inferece: GW-parameters-dependent ---
def infere_from_GWpars(file,BG_pars,sampler_args=sampler_args,dt=15,TAG='',lisaCosmoNoise=None):
    # import file
    file_path = Path(file)
    file_in   = file_path.stem
    file_out  = file_in.replace('filtered','chain')

    # --- foreground ---
    # extract tdi
    tdi, df = h5io.load_array(file, 'tdi', 'df')
    # Sr = h5io.load_array(file, 'spec/Sr')[0]
    df = df['df']
    # make frequency vector
    fmax = 1 / (2 * dt) # Get the maximum frequency
    f    = np.arange(df, fmax + df, df)
    
    # --- LISA noise ---
    lisa_noise = get_noise_model('SciRDv1', f)
    Sn         = lisa_noise.psd(option='A', tdi2=False) # could be A, E, X, Y, XY

    # --- SGW signal ----
    A_bg = BG_pars["A"] # h^2 Om
    rho = BG_pars["rho"]
    fp  = BG_pars["fp"]
    SN_cosmo = omega(f, A_bg, rho, fp)*omega2aet(f, lisa_noise)

    # --- generate noise ---
    if lisaCosmoNoise is None:
        An = generate_noise(Sn+SN_cosmo,df) # LISA + cosmo noise
        Af = generate_noise(Sn,df)          # just LISA noise
        AF = Af+tdi[0]                      # add foreground (no cosmo)
        Sr = 2*df*gaussian_filter1d(np.abs(AF)**2,sigma=500) # smoothed LISA+foreground
        del Af, AF
    else:
        An, Sr = lisaCosmoNoise
    A  = An+tdi[0]   # add foreground (cosmo)
    # select frequency window
    dfp = np.exp(2*rho*log(10)**(3./2))  # such that: omega_2d(fp*dfp) = 1e-2*A
    Dfp = dfp**10                        # increase window: log(Dfp=dfp^n) = n*log(dfp)
    fmin, fmax = fp*Dfp**[-1,1]
    inds   = np.where((fmin<f)&(f<fmax)) # np.where(np.logical_and(f >= 3.5e-3, f < 5e-3))
    finds  = f[inds]
    # Sn_ind = lisa_noise.psd(option='A', tdi2=False, freq=finds)                              # LISA noise (Earth)
    Sr_ind = Sr[inds]                                                                          # foreground (astro)
    # Om_ind = omega_2d(finds, 10**p[:,0], 10**p[:,1], 10**p[:,2])*omega2aet(finds, lisa_noise)  # background (cosmo)
    Sn_fit = lambda p: Sr_ind + omega_2d(finds, 10**p[:,0], 10**p[:,1], 10**p[:,2])*omega2aet(finds, lisa_noise)
    # save noise (in frequency window)
    np.save(noise_dir+f"{file_in.replace('filtered','noise')}{TAG}.npy",[finds,An[inds],A[inds],Sr_ind])

    # --- INFERENCE ----------------------------------------------------------------
    # extract sampler parameters
    nwalkers, ndims, nsteps = sampler_args[['nwalkers','ndims','nsteps']]
    ntemps = int(sampler_args.get('ntemps',1))    # defaults to 1. Eryn doesn't like numpy int types
    burn = sampler_args.get('burn',int(nsteps/3)) # defaults to nsteps/3
    
    # Set up prior bounds for the three parameters
    logA_min, logA_max     = log10(A_bg) + [-2,2]  # max(-12,), min(-7,)
    logRho_min, logRho_max = log10(rho*1.1**np.array([-1,1])) # such that omega(fp*dfp**2,A_bg,rho+-,fp) is also 1e-2*A
    logf_min, logf_max     = log10([fmin,fmax])
    print("\nParameter window:")
    print(f"f: ({fmin:.1e}, {fmax:.1e})")
    print(f"A: ({10**logA_min:.1e}, {10**logA_max:.1e})")
    print(f"ρ: ({10**logRho_min:.1e}, {10**logRho_max:.1e})\n")
    priors_in = {
            0: uniform_dist(logA_min,logA_max), # log(A)
            1: uniform_dist(logRho_min,logRho_max), # log(ρ)
            2: uniform_dist(logf_min,logf_max), # log(fp)
            # 0: uniform_dist(-12, -6),
            # 1: uniform_dist(-3, -1),
            # 2: uniform_dist( -4, -1),
            }
    priors = ProbDistContainer(priors_in)
    # fit LISA+galaxy+SGWB noise
    lfunc = loglike([2*df*np.absolute(A[inds])**2], finds, noise=Sn_fit) # A = An (noise LISA+SGWB) + tdi (galaxy)
    
    # Save the chains in a h5 file
    # backend = HDFBackend("a_fname_here.h5
    
    tempering_settings=dict(ntemps=ntemps)
    truths = log10([A_bg, rho, fp])
    
    ensemble = EnsembleSampler(
                nwalkers,
                ndims,  # dimensionality of problem
                lfunc.wishart,
                priors,
                tempering_kwargs=tempering_settings,
                args=None,
                vectorize=True,) # Add backend=backend in order to save the chains

    # Draw from prior for initializing each walker - note the shape
    # p0_per_walker = priors.rvs(size=(ntemps, nwalkers))
    # Or alternatively, draw from close the true value to make things easier
    p0_per_walker = np.random.normal(np.array(truths), np.ones(ndims) * 1e-2, size=(ntemps, nwalkers, ndims))
    # Compute llh at initial values
    llh0 = lfunc.wishart(p0_per_walker.reshape(nwalkers*ntemps, ndims)).reshape((ntemps, nwalkers))
    # Set up initial MCMC state
    state = State(p0_per_walker, log_like=llh0,)

    # Run the MCMC
    ensemble.run_mcmc(state, nsteps, burn=burn, progress=True)
    np.save(chain_dir+f'{file_out}{TAG}.npy',ensemble.get_chain())
    # samples = ensemble.get_chain()['model_0'][:,0].reshape(-1, ndims)
    
    del tdi, A, lfunc, ensemble
    # del chain, chain2, samples_noise_only, c, fig
    gc.collect()
    return An, Sr

### --- inferece: run both w/ and w/o GW pre-injection ---
def infere(file,fileNoGW='auto',sampler_args=sampler_args,dt=15):
    # import file
    file_path = Path(file)
    file_in   = file_path.stem

    print("".center(80,":"))
    print(f"Running inference on {file_in}")
    print("".center(80,":"))

    # extract SGWB parameters
    BG_pars = getSGW_pars(file)
    
    # ------------ no GW file -----------------
    match fileNoGW:
        case 'auto':
            file_noGW = glob(file.split('fp_')[0]+'noGW*')[0]
            print(f"Found 'no GW' file {Path(file_noGW).stem}")
        case str():
            file_noGW = fileNoGW
            print(f"Attempting to use 'no GW' file {file_noGW}")
        case _:
            print(f"Missing no GW file.")
            return
    
    # run inference on file w/o GW
    lisaCosmoNoise = infere_from_GWpars(file_noGW,BG_pars,TAG="_"+"".join(file_in.partition('fp_')[1:]))
    print(f"\n✅ Inference of {file_in} completed!\n\n\n")

    # run inference on file w/ GW
    infere_from_GWpars(file,BG_pars,lisaCosmoNoise=lisaCosmoNoise)


# main
if __name__=="__main__":
    # file_path = '/media/marco/TrekStor/LISA_data/sangriav2/resolved/scan2/'
    # file_path = '/home/marco/LISA_data/sangriav2/resolved/'
    file_path = '/home/mfinetti@UA.PT/LISA/LISA_data/sangriav2/resolved/scan7/'
    file_name = 'filtered_SNRthr_True'
    file      = file_path + file_name
    chain_dir = file_path+'chains/'
    noise_dir = file_path+'noises/'

    ### infere single file
    # file     = 'filtered_SNRthr_True_fp_3.1e-03_A_1e-09_rho_0.01.h5'
    # fileNoGW = 'auto' # file_path + 'filtered_SNRthr_True_noGW.h5'
    # infere(file,fileNoGW=fileNoGW)
    
    # import itertools as it
    # # # run grid of omega templates
    # # n    = 6                   # grid  
    # # As   = np.logspace(-9,-8,2)
    # # rhos = [5e-3]#np.logspace(-2,-.5,n)
    # # fps  = np.logspace(log10(3e-4),log10(2e-3),n)
    # # pars = list(it.product(As,rhos,fps))

    # get index
    import argparse
    parser = argparse.ArgumentParser(description="Run gwg.icloop filtering on a (set of) .h5 files.")
    parser.add_argument("--idx", required=False, default=None, type=int, help="SGWB list index (defaults to None)")
    args = parser.parse_args()
    idx = args.idx

    # # get file
    # A_bg, rho, fp = pars[idx]
    files = glob(file+'*')
    # files = [f for f in files if 'A_1e-09' in f and ('fp_3.1e-03' in f or 'fp_1.2e-03' in f)] # temp: select benchmarks
    files = [f for f in files if "noGW" not in f]
    files.sort()

    # if --idx parameter is provided, run just the corresponding file
    if idx is not None:
        files=[files[idx-1]]

    for i, file in enumerate(files,start=1):
        print(f"Running file # {i if idx is None else idx}") 
        infere(file)
