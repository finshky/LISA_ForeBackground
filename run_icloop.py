"""
Perform iterative bright-source subtraction (IBSS) on simulated LISA
data using the gwg package. The script identifies and subtracts
individually resolvable Galactic binaries according to a prescribed
signal-to-noise ratio (SNR) threshold, iteratively estimating the
underlying stochastic floor. An additional cosmological stochastic
signal can be included in the noise PSD used by the subtraction
algorithm to investigate its impact on source resolvability. The script
supports parameter scans over log-normal and flat cosmological spectra
and saves the catalogues of resolved sources, residual TDI data and
estimated stochastic-floor spectra in HDF5 format.
"""
import numpy as np
import gwg
import ldc.io.hdf5 as h5io
from ldc.lisa.noise import get_noise_model
from ldc.waveform.fastGB import FastGB
# import ldc.waveform.fastGB as fastGB
# from fastgb import fastgb
# from ldc.common.constants import SPEED_OF_LIGHT, GM_SUN, PARSEC, ASTRONOMICAL_YEAR # Marco
from lisaconstants import SPEED_OF_LIGHT, GM_SUN, PARSEC, ASTRONOMICAL_YEAR
from ldc.common.series import TDI, XYZ2AET, FrequencySeries
import matplotlib as mpl
import matplotlib.pyplot as plt
# from gbgpu.gbgpu import GBGPU
import xarray as xr
from glob import glob
from pathlib import Path
import argparse
import itertools as it
import gc
from GW_templates import *
from utilities import *
# from memory_profiler import profile

rcparams = {}
rcparams['axes.linewidth'] = 0.5
rcparams['font.family'] = 'serif'
rcparams['font.size'] = 22
rcparams['legend.fontsize'] = 16
rcparams['mathtext.fontset'] = "stix"
rcparams['text.usetex'] = True
# mpl.rcParams.update(rcparams) # update plot parameters

# try:
#     import cupy as xp
#     from cupy.cuda.runtime import setDevice
#     from gbgpu.gbgpu import GBGPU
#     from gbgpu.utils.constants import *
#     gbgpu_available = True
#     print("Found CUPY and GBGPU. Will attempt to use both packages.\n")
# except ModuleNotFoundErrfor:
#     import numpy as xp
#     gbgpu_available = False
gbgpu_available = False

freqwin = 2000; print(f"!!!freqwin set to {freqwin}!!!")
maxiter = 4

cat_snr_thresh  = False # select catalogues with SNR>cat_snr_thresh (can be True->1, False or None)
snr_thresh      = 7     # choose an SNR threshold for the iterative algorithm
do_extra_smooth = False # perform extra smoothing for the estimated noise curve
order           = 300   # order of the extra smoothing polynomial
ovrsmpl         = 4     # buffer size for the GB class
tol             = 0.1   # stop iterative subtraction if the smoothed noise change is below tol (in all channels) 

years = 4
duration = years * ASTRONOMICAL_YEAR # [sec]
dt = 15 # The cadence [sec]
df = 1/duration  # The frequency resolution

# default base tag
tag = f'filtered'
if cat_snr_thresh:
    tag += f"_SNRthr_{cat_snr_thresh}"
if years!=4:
    tag += f"_yr_{years}"
if maxiter!=4:
    tag += f"_maxIter_{maxiter}"
if freqwin!=2000:
    tag += f"_freqwin_{freqwin}"

GB = FastGB(delta_t=dt, T=duration) # GBGPU(use_gpu=gbgpu_available)

fmax = 1 / (2 * dt) # Get the maximum frequency
fvec = np.arange(0+df, fmax + df, df)

# Get the analytic noise for A, E,and T channels (SciRDv1)
lisa = get_noise_model('SciRDv1', fvec) 
SN_AE = lisa.psd(option="A", freq=fvec) 
SN_T  = lisa.psd(option="T", freq=fvec)


def plotNoiseNikos(f,fvec,instr_noise,AET,fig_dir,data_file,TAG):
    print(' > Making test plot...')
    A,E,T = [AET[k] for k in 'AET']
    plt.figure(figsize=(14,8))
    plt.loglog(f, 2*df*np.abs(A)**2, label='TDI A', color='lightskyblue')
    plt.loglog(f, 2*df*np.abs(E)**2, label='TDI E', color='orange', alpha=.8)
    plt.loglog(f, 2*df*np.abs(T)**2, label='TDI T', color='lightseagreen')
    plt.loglog(fvec, instr_noise['A'], 'k', lw=2, label='A, E noise')
    plt.loglog(fvec, instr_noise['T'], 'dimgrey', lw=2, label='T noise')
    plt.legend(loc='upper left')
    plt.xlim(5e-5, f[-1])
    plt.ylim(1e-46, 1e-36)
    plt.ylabel(r'[$1/\mathrm{Hz}$]')
    plt.xlabel(r'Frequency [$\mathrm{Hz}$]')
    plt.savefig(fig_dir/f"{data_file.rsplit('.', 1)[0]}{TAG}_inidata.png")
    plt.close('all')

def plotNoiseBoh(f,AET,S1,S1r,fvec,instr_noise,fig_dir,data_file,TAG):
    plt.figure(figsize=(14,8))
    plt.loglog(f, 2*df*np.absolute(AET.A)**2, label='TDI A', color='lightskyblue')
    plt.loglog(f, S1r['A'], label='TDI A [Smoothed]', color='crimson')
    if do_extra_smooth:
        plt.loglog(f, S1['A'], label='TDI A [Extra Smoothed]', color='orange', linestyle='-.')
    plt.loglog(fvec, instr_noise['A'], 'k', lw=2, label='A, E noise')
    plt.legend(loc='upper left')
    plt.xlim(5e-5, f[-1])
    plt.ylim(1e-46, 1e-36)
    plt.ylabel(r'[$1/\mathrm{Hz}$]')
    plt.xlabel(r'Frequency [$\mathrm{Hz}$]')
    plt.savefig(fig_dir/f"{data_file.rsplit('.', 1)[0]}{TAG}_outdata.png")
    plt.close('all')

# @profile
def run_icloop(data_files, exceptions=[], SN_cosmo=0, TAG=tag,
    plots=False,
    globFiles=False,
    save_original_noise=False,
    save_iter=False,
    **kwargs):
    '''Run the iterative bright source subtraction algorithm.'''
    instr_noise = {"A": SN_AE + SN_cosmo, "E": SN_AE + SN_cosmo, "T": SN_T, "f": fvec}

    if isinstance(SN_cosmo,(int,float)) and SN_cosmo==0:
        print("Running icloop w/o BG")
    
    for data_file in data_files:
        # skip exceptions
        if data_file in exceptions:
            continue
        # extract data
        data_file_no_ext = str(Path(data_file).with_suffix('')) # remove extension (if any)
        file_name        = Path(data_file).stem
        if globFiles:
            data_sub_files = sorted(glob(data_file_no_ext + '*'))
        else:
            data_sub_files = [data_file_no_ext + '.h5'] # We add more files here, in case we split the original big catalogue
        
        print(f'\n > Loading catalogue: {file_name}')
        cats, units = h5io.load_array(data_sub_files[0], 'cat')
        # filter catalogue by snr
        if cat_snr_thresh:
            print(f"\nSelecting sources with snr>{cat_snr_thresh*1}\n")
            cats = cats[cats['snr2']>cat_snr_thresh**2]
        tdi, tdi_attrs = h5io.load_array(data_sub_files[0], 'tdi')
        print(f"✅ Loaded {Path(data_sub_files[0]).stem}")
        cats = [cats]

        cat_fields = [
                'Name',
                'Amplitude',
                'EclipticLatitude',
                'EclipticLongitude',
                'Frequency',
                'FrequencyDerivative',
                'Inclination',
                'InitialPhase',
                'Polarization',
                'snr2',
                 ]
        
        # if catalog was split, add further sub-catalogs and data here
        for fn in data_sub_files[1:]:
            try:
                cat = h5io.load_array(fn, 'cat', full_output=False)[cat_fields]
                # filter catalogue by snr
                if cat_snr_thresh:
                    cat = cat[cat['snr2']>cat_snr_thresh**2]
                cats.append(cat) # temporary fix to merge different catalogues
                # cat = h5io.load_array(fn, 'cat', full_output=False)
                tdi += h5io.load_array(fn, 'tdi', full_output=False)
                print(f"✅ Added {Path(fn).stem}")
                # cats = np.hstack([cats,cat])
                # print(f"✓ Stacked.")
                
            except:
                raise ValueError(f"❌ Couldn't load/add {Path(fn).stem}! Skipping file.")
                continue
        cat = np.hstack(cats)
        del cats

        df = tdi_attrs['df']
        A = FrequencySeries(tdi[0,:], df=df, kmin=0)
        E = FrequencySeries(tdi[1,:], df=df, kmin=0)
        T = FrequencySeries(tdi[2,:], df=df, kmin=0)
        f = A.f # Get the frequency array

        AET = TDI({'A': A, 'E':E, 'T':T})

        # if save_original_noise:
        #     fname = out_dir/f"{TAG}_original.h5"
        #     print(f"Saving original noise (pre-subtraction) to\n{fname}")
        #     h5io.save_array(fname, AET.to_array(), name="tdi", df=df)                 # reduced tdi
        #     # h5io.save_array(fname, xr.Dataset(S1).to_array(), name="spec/S", df=df)   # smooth
        #     # h5io.save_array(fname, xr.Dataset(S1r).to_array(), name="spec/Sr", df=df) # extra smooth


        if plots:
            plotNoiseNikos(f,fvec,instr_noise,AET,fig_dir,data_file,TAG)    

        dutyc = 1.
        print(f' > Will use duty cycle = {dutyc}\n\n')

        # CAREFUL THE OVERSAMPLE FOR VOYAGE = 1 [!][!][!][!][!][!]

        print(' > Starting main loop')
        AET, S1, S1r, cat = gwg.icloop(AET, GB, cat, instr_noise,
            deltaf=freqwin, maxiter=maxiter, duty_cycle=dutyc, 
            snr_thresh2=snr_thresh**2, tol=tol, batch_size=1000, 
            tag=str(fig_dir/f"{file_name}{TAG}_"), 
            doplot=plots, oversample=ovrsmpl,
            dt=dt, T=duration, # Marco: perhaps these only if gbgpu_available 
            use_gbgpu=gbgpu_available,
            methoduse='median', 
            extra_smooth=do_extra_smooth,
            order=order,
            # save_original_noise=save_original_noise,
            # save_iter=save_iter,
            **kwargs
            )
        plt.close('all')

        fname = out_dir/f"{TAG}.h5" # + data_file
        print(f' > Done. Now making final plot and saving data to {fname}.')

        # Export catalogue
        h5io.save_array(fname, cat, name="cat", mode='w', **units)                # create file and save catalogue, then append:
        h5io.save_array(fname, AET.to_array(), name="tdi", df=df)                 # reduced tdi
        h5io.save_array(fname, xr.Dataset(S1).to_array(), name="spec/S", df=df)   # smooth
        h5io.save_array(fname, xr.Dataset(S1r).to_array(), name="spec/Sr", df=df) # extra smooth

        # Make final plot
        if plots:
            plotNoiseBoh(f,AET,S1,S1r,fvec,instr_noise,fig_dir,data_file,TAG)
        
        del tdi, cat, units, tdi_attrs, AET, S1, S1r, A, E, T # Delete the data to save some memory
        gc.collect() # run the gargage collector (clear some memory)
        print(f' >>> Finished {data_file} \n')

def run_icloop_grid(As,rhos,fps,data_files,exceptions=[],index=None):
    # make list out of grid of parameters
    pars = list(it.product(As,rhos,fps))
    
    # if index is an integer, run only pars[index]
    if index is not None:
        pars = [pars[index]]
    for parIdx, (amp, rho, fp) in enumerate(pars,start=1):
        if index!=None:
            parIdx = index
        print(f"".center(30,'-'))
        print(f"Running icloop {parIdx} with SGWB:")
        print(f"fp: {fp:.1e}")
        print(f"A : {amp:.3}")
        print(f"ρ : {rho:.3}")
        print(f"".center(30,'-'))
        SN_cosmo = omega(fvec, amp, rho, fp)*omega2aet(fvec,lisa)
        # change tag
        TAG = tag+f"_fp_{fp:.1e}_A_{amp:.2}_rho_{rho:.2}"
        run_icloop(data_files,exceptions=exceptions,SN_cosmo=SN_cosmo,TAG=TAG)

def run_icloop_grid_pl(As,data_files,exceptions=[],index=None):
    # make list out of grid of parameters
    pars = As
    
    # if index is an integer, run only pars[index]
    if index is not None:
        pars = [pars[index]]
    for parIdx, amp in enumerate(pars,start=1):
        if index!=None:
            parIdx = index
        print(f"".center(30,'-'))
        print(f"Running icloop {parIdx} with SGWB:")
        print(f"A : {amp:.3}")
        print(f"".center(30,'-'))
        SN_cosmo = np.full(len(fvec),amp)*omega2aet(fvec,lisa)
        # change tag
        TAG = tag+f"_A_{amp:.2}"
        run_icloop(data_files,exceptions=exceptions,SN_cosmo=SN_cosmo,TAG=TAG)

def run_icloop_statistics(pars,data_files,ninstances=3,exceptions=[]):
    '''Run iterative algorithm for multiple instances of the same parameters, for statistics.
    This function has to be tested.
    '''
    # for parIdx, (amp, rho, fp) in enumerate(pars,start=1):
    #     for inst in range(1,ninstances+1):
    #         idx_ = (parIdx-1)*ninstances + inst
    #         if idx!=None and idx!=idx_:  # if idx is an integer, run only pars[idx]
    #             continue
    #         print(f"".center(30,'-'))
    #         print(f"Running icloop {idx_}/{len(pars)*ninstances} (instance {inst} of parameter set {parIdx})")
    #         print(f"    with SGWB")
    #         print(f"    fp: {fp:.1e}")
    #         print(f"    A : {amp:.3}")
    #         print(f"    ρ : {rho:.3}")
    #         print(f"".center(30,'-'))
    #         SN_cosmo = omega(fvec, amp, rho, fp)*omega2aet(fvec,lisa)
    #         # change tag
    #         TAG  = tag + f"_fp_{fp:.1e}_A_{amp:.2}_rho_{rho:.2}"
    #         TAG += f"_inst_{inst}"
    #         run_icloop(data_files,exceptions=exceptions,SN_cosmo=SN_cosmo,TAG=TAG)


if __name__=="__main__":
    # path = '/home/mfinetti@UA.PT/LISA/LISA_data/sangriav2/tdi/'
    path = '/home/marco/LISA_data/sangriav2/tdi/'
    out_dir  = Path(path).parent/'resolved'/'scan_nes'
    # out_dir  = Path(path).parent/'resolved'/'scan_no_extra_smooth'
    out_dir.mkdir(parents=True, exist_ok=True)      # make dir if doesn't exist
    fig_dir  = out_dir/'figs' # 'figures/path/'
    fig_dir.mkdir(parents=True, exist_ok=True)      # make dir if doesn't exist

    data_files = [path + 'data_dgb_4_years_snrThr_1.h5'] #'data_dgb_years_4_snrThr_1.h5']
    # data_files = [path + 'data_4_years_snrThr_1.h5'] #'data_dgb_years_4_snrThr_1.h5']
    exceptions = [] # 'cat_new_gw_only_cut_low_freq_gbgpu.h5'

    ## run instance w/o BG
    # run_icloop(data_files,exceptions=exceptions,TAG=tag+"_noBG",)

    # run single omega template
    # amp, rho, fp = 1e-9, 1e-2, np.logspace(np.log10(3e-4),np.log10(8e-3),8)[5] # gives ~3.1e-3
    # SN_cosmo = omega(fvec, amp, rho, fp)*omega2aet(fvec,lisa)
    # amp = 1e-10
    # p   = -.2
    # SN_cosmo = power_law(fvec,1e-10,-.2)*omega2aet(fvec,lisa)
    # TAG = tag+f"_A_{amp:.2}_p_{p:.2}"
    # run_icloop(data_files,exceptions=exceptions,SN_cosmo=SN_cosmo,TAG=TAG,save_original_noise=out_dir,save_iter=out_dir)

    # parse arguments
    parser = argparse.ArgumentParser(description="Run gwg.icloop filtering on a (set of) .h5 catalogues.")
    # parser.add_argument("--fp", required=False, type=int, default=fp, help="SGWB peak frequency (defaults to 3e-3)")
    parser.add_argument("--idx", required=False, type=int, default=None, help="SGWB list index (1-counting, defaults to None)")
    args  = parser.parse_args()
    index = args.idx-1

    ## run grid of omega templates
    m, n = 8, 4         # grid dimensions
    rhos = [1e-2,1e-1]
    fps  = np.logspace(np.log10(3e-4),np.log10(8e-3),m)  
    fps  = fps[:2]
    As   = np.logspace(-10,-7,n)
    run_icloop_grid(As,rhos,fps,data_files,exceptions=exceptions,index=index)

    # run power law
    # As = np.logspace(-10.6,-9.6,6)
    # dA = As[1]/As[0]
    # A  = As[-1]
    # As = np.array([As[-1]*dA**n for n in range(1,4)])
    # run_icloop_grid_pl(As,data_files,exceptions=exceptions,index=index)

    ## run multiple instances (statistics)
    # ninstances = 3
    # pars = np.array([
    #         [1e-9, 1e-2, 3e-3]
    #     ])
    # run_icloop_statistics(pars,data_files,ninstances=ninstances,index=idx)

    print('\n >>> ✅ Run iterative foreground is done <<< ')