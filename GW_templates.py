"""
Define the spectral templates and physical conversions used to model
the stochastic components of LISA data. The module implements the
instrumental noise PSD, the six-parameter effective template for the
unresolved Galactic binary signal, and cosmological stochastic signals
described by log-normal and power-law spectra. It also provides the
sky-averaged LISA response function, conversions between TDI spectral
quantities, strain and gravitational-wave energy density, and functions
for constructing combined spectral models. Vectorized implementations,
parameter labels and auxiliary spectral-processing functions are
included to support Bayesian inference and visualization.
"""
import numpy as np
import pandas as pd
from numpy import pi, sin, cos, log, log10
from glob import glob
from pathlib import Path
from ldc.lisa.noise import get_noise_model
from lisaconstants import SPEED_OF_LIGHT, GM_SUN, PARSEC, ASTRONOMICAL_YEAR
from scipy import ndimage

# labels
parDict       = pd.Series({"A":r"$A_\text{cos}$","rho":r"$\rho$","fp":r"$f_p$"})
parLogDict    = pd.Series({"A":r"$\log_{10}\ A_\text{cos}$","rho":r"$\log_{10} \rho$","fp":r"$\log_{10} f_p$"})
labelsBG      = parLogDict.values
labelsLISA    = [r"$\log_{10}S_a$",r"$\log_{10}S_i$"]
labelsFG      = [r"$\log_{10}\ A_\text{ast}$","t",r"$\alpha$",r"$\log_{10}\ f_1$",r"$\log_{10}\ f_2$",r"$\log_{10}\ f_k$"]
labelsLISA_FG = labelsLISA + labelsFG
labels        = np.concatenate([labelsLISA_FG,labelsBG])
title_BG      = lambda BGpars: "   ".join(fr"{parDict[k]:<3}={BGpars[k]:.0e}" for k in BGpars.keys())

# lisa noise parameters
truths_LISA   = (3e-15)**2, (15e-12)**2
Sa = log10(truths_LISA[0])  # acceleration noise
Si = log10(truths_LISA[1])  # optical path noise

# ---   SGWB   --------------------------------------------
# inflation template: log-normal bump (from 2407.04356)
def omega(f, amp, rho, fp):
    return amp * np.exp(-(2 * rho**2)**-1 * (np.log10(f / fp))**2)

def omega_2d(f, amp, rho, fp): 
    return amp[:,None] * np.exp(-(2 * rho[:,None]**2)**-1 * (np.log10(f / fp[:,None]))**2)

def omega_from_pars(f, pars):
    amp, rho, fp = pars
    return omega(f, amp, rho, fp)

def omega_2d_from_pars(f, amp, rho, fp):
    amp, rho, fp = pars
    return omega_2d(f, amp, rho, fp)

def power_law(f,amp,p,fstar=1e-3):
    return amp * (f/fstar)**p

def fit_func_fr(fr,aet=False,BG='auto',n_BG_pars=3):
    lisa     = get_noise_model('SciRDv1', fr)
    Sn_model = noise_model(fr) # LISA noise
    idx_FG   = n_BG_pars+2
    if BG=='auto':
        BG=lambda f, p: omega_from_pars(f, 10**p[labelsBG])
    if aet:
        fit_func = lambda p: BG(fr, p)*omega2aet(fr,lisa) \
                + Sn_model(p[labelsLISA]) \
                + foreground_vs_par(fr, p[labelsFG])  
    else:
        fit_func = lambda p: BG(fr, p[labelsBG]) \
                + (Sn_model(p[labelsLISA]) \
                + foreground_vs_par(fr, p[labelsFG]))*aet2omega(fr,lisa)
    return fit_func

def fit_func_fr_2d(fr,aet=False,BG='auto',n_BG_pars=3):
    lisa     = get_noise_model('SciRDv1', fr)
    Sn_model = noise_model(fr) # LISA noise
    idx_FG   = n_BG_pars+2
    if BG=='auto':
        BG=lambda f, p: omega_from_pars(f, 10**p[labelsBG])
    if aet:
        fit_func = lambda p: BG(fr, p)*omega2aet(fr,lisa) \
                + Sn_model(p[labelsLISA]) \
                + foreground_vs_par_2d(fr, p[labelsFG].T)  
    else:
        fit_func = lambda p: BG(fr, p[labelsBG]) \
                + (Sn_model(p[labelsLISA]) \
                + foreground_vs_par_2d(fr, p[labelsFG].T))*aet2omega(fr,lisa)
    return fit_func
    
# transform
def response_AE(f, lisa):
    """ The sky averaged LISA response function for the A and E TDI channels."""
    lisaLT = lisa.arm_length/SPEED_OF_LIGHT
    x = 2.0 * np.pi * lisaLT * f 
    return np.absolute(9/20 /(1 + (3 *x/4)**2 ) * ((16 * x**2 * np.sin(x)**2))) / 2

## amplitude conversions
H0_     = 67.1
H0overh = 100/(1e3*PARSEC) # H0 = 100 h km/s/Mpc
def omega2aet(f, lisa):
    '''Conversion *factor* from the energy density h^2 Omega to AET (TDI) amplitude.
    Multiply the noise by this factor to obtain the equivalent AET.
    '''
    fac = 4*np.pi**2 / (3 * H0overh**2)
    return response_AE(f, lisa) / (fac * f**3)

def aet2omega(f, lisa):
    '''Conversion *factor* from AET (TDI) amplitude to the energy density h^2 Omega.
    Multiply the noise by this factor to obtain the equivalent h^2 Omega.
    '''
    fac = 4*np.pi**2 / (3 * H0overh**2)
    return fac * f**3 / response_AE(f, lisa)

def aet2omega_old(f, lisa):
    '''Or use aet/omega2aet()'''
    pc    = 3.08567758149136727e+16
    H0    = 67.1
    h2    = 0.67**2
    H0_SI = H0 * 1000 / (1e6 * pc)
    Om = (4 * np.pi**2 * f**3 ) / (3 * H0_SI * H0_SI )
    return (h2 * Om)/response_AE(f, lisa)

def aet2strain(f, A, lisa):
    return (2*f/response_AE(f, lisa) * A)**.5

def instantStrain2strain(f,h0,years=4):
    Tobs = years * ASTRONOMICAL_YEAR # [sec]
    return (Tobs*f)**.5 * h0

def strain2omega(f, hc, kind='characteristic',**kwargs):
    fac = 2*np.pi**2 / (3 * H0overh**2)
    match kind:
        case 'characteristic':
            pass
        case 'instant':
            hc = instantStrain2strain(f,hc,**kwargs)
        case _:
            raise ValueError(f"Invalid argument kind:{kind}. Should match 'characteristic' or 'instant'")
    return fac * f**2 * hc**2

def fDomainStrain2omega(f, s):
    fac = H0overh**-2 * 8*np.pi**2/3
    return fac * f**4 * np.abs(s)**2

def sqrtPSD2omega(f, p):
    fac = H0overh**-2 * 8*np.pi*GRAVITATIONAL_CONSTANT/(3*c**2)
    return fac * f * p**2

def sqrtPSD1side2omega(f,p):
    fac = H0overh**-2 * 2*np.pi**2/3
    return fac * f**3 * p**2



# ---   noise   -------------------------------------
clight = 299792458.0
lisaLT = 2.5e9/clight # LISA arm length/c

class noise_model:
    """
      Class for the noise model. We only need the f-vector to evaluate it
    """
    def __init__(self, fvec):
        # self._f = xp.array(fvec) # Ensure we get cuda array
        self._f = np.array(fvec)
        
    def eval(self, params):
        """LISA noise model for AE channels. The parameters are the log-base-10 of the acceleration and 
            displacement noises.
        """
        # params = xp.array(params) # <---- Ensure it's a numpy or cupy array
        params = np.array(params)
        # Be careful with the dimensions here
        if params.ndim == 1:
            Sa, Si = params[:,None]
        else:
            Sa, Si = params[:,0], params[:,1]
        x   = 2.0 * pi * lisaLT * self._f
        # pm, aka test masses acceleration noise
        Spm = 10**(Sa[:,None]) * (1.0 + (0.4e-3/self._f)**2) * (1.0+(self._f/8e-3)**4) * (2.0*pi*self._f)**(-4.) * (2.0*pi*self._f/clight)**2 
        # optical, aka interometric noise
        Sop = 10**(Si[:,None]) * (1.0 + (2e-3/self._f)**4) * (2.0 * pi * self._f/clight)**2
        # total
        S0  = 8.0 * sin(x)**2 * (2.0 * Spm * (3.0 + 2.0*cos(x) + cos(2.*x)) + Sop * (2.0 + cos(x)))
        return np.array(S0).squeeze()
    def __call__(self, p):
        return self.eval(p)

def foreground(fvec, log_amplitude, tilt, alpha, log_fr1, log_fr2, log_kn):
    # logarithmic parameters
    amp = 10**log_amplitude
    fr1 = 10**log_fr1
    fr2 = 10**log_fr2
    kn  = 10**log_kn
    # fvec    = np.array(fvec)
    # model
    Om_gw_f = amp *(fvec/1e-3)**tilt *np.exp(-(fvec/fr1)**alpha
                )  *0.5*(1.0 + np.tanh((kn-fvec)/fr2) )
    return Om_gw_f

def foreground_2d(fvec, log_amplitude, tilt, alpha, log_fr1, log_fr2, log_kn):
    # fvec = np.array(fvec)
    # logarithmic parameters
    amp = 10**log_amplitude[:,None]
    fr1 = 10**log_fr1[:,None]
    fr2 = 10**log_fr2[:,None]
    kn  = 10**log_kn[:,None]
    # model
    Om_gw_f = amp *(fvec/1e-3)**tilt[:,None] *np.exp(-(fvec/fr1)**alpha[:,None])  *0.5*(1.0 + np.tanh((kn-fvec)/fr2) )
    return Om_gw_f

def foreground_vs_par(fvec, par):
    log_amplitude, tilt, alpha, log_fr1, log_fr2, log_kn = par
    return foreground(fvec, log_amplitude, tilt, alpha, log_fr1, log_fr2, log_kn)

def foreground_vs_par_2d(fvec, par):
    log_amplitude, tilt, alpha, log_fr1, log_fr2, log_kn = par
    return foreground_2d(fvec, log_amplitude, tilt, alpha, log_fr1, log_fr2, log_kn)

def logf_from_Tobs(Tobs,a,b):
    '''Frequency-Tobs relation
    log10(f) = a*log10(Tobs)+b 
    This relation holds for f1 and fk.
    Eq. 7 of PhysRevD.104.043019.
    '''
    return a*log10(Tobs)+b

def median_smooth(data,size=1000,norm=1/0.7023319615912207):
    return ndimage.median_filter(data, size=size) * norm