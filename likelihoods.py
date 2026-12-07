"""
Implement the likelihood functions used for Bayesian inference of the
stochastic components of LISA data in the frequency domain. The module
provides scalar and vectorized implementations of the Wishart
log-likelihood, allowing the comparison of observed power spectra
with parametrized spectral models for individual or multiple parameter
vectors. It also includes auxiliary functions for flat log-priors,
log-posterior evaluation and the numerical handling of non-finite
likelihood values.
"""
import numpy as np

# old, 1d likelihood 
class loglike_1d():
    def __init__(self, data, fvec, nseg=1, whiten=False, noise=None, infs=-1e300, ):
        self._D2  = np.array(data)
        self._f   = fvec
        self._inf = infs
        self._Sn  = noise
        self._nch = len(data)
        self.kseg = nseg
        self.const = np.sum((self.kseg - self._nch) * np.log(self._D2).real)
        self.const += np.sum((self.kseg - self._nch) * self._nch * np.log(self.kseg))
        self.yy = 2.0*self.kseg*self._D2/self._Sn if whiten else 2.0*self.kseg*self._D2
    
    def take_care_numerics(self, A):
        """ Utility function to take care of large values or nans
        """
        return np.nan_to_num(A, copy=True, nan=self._inf, posinf=self._inf, neginf=self._inf)

    def wishart(self, theta):
        """The Wishart likelihood.
        """                  
        Sn = self._Sn(theta)
        L = - np.sum( self.kseg*( self._D2/Sn + self._nch*np.log(Sn)) ).real
        # L_E
        return self.take_care_numerics(L + self.const)

def logprior(theta):
    """ The log-prior. Just flat priors.
        Check if parameters are in bounds basically. 
    """
    # set prior to 1 (log prior to 0) if in the range and zero (-inf) outside the range
    lp = 0. if np.all((theta > cmin) & (theta < cmax)) else -np.inf
    return lp

def logposterior(theta, loglikelihood):
    """ The natural logarithm of the joint posterior.
    """
    lp = logprior(theta) # get the prior
    # if the prior is not finite return a probability of zero (log probability of -inf)
    if not np.isfinite(lp):
        return -np.inf
    # return the likelihood times the prior (log likelihood plus the log prior)
    return lp + loglikelihood(theta)

##############################################################
# 2d likelihood (added axis=1 to L)
class loglike():
    def __init__(self, data, fvec, nseg=1, whiten=False, noise=None, infs=-1e300, ):
        self._D2  = np.array(data)
        self._f   = fvec
        self._inf = infs
        self._Sn  = noise
        self._nch = len(data)
        self.kseg = nseg
        self.const = np.sum((self.kseg - self._nch) * np.log(self._D2).real)
        self.const += np.sum((self.kseg - self._nch) * self._nch * np.log(self.kseg))
        self.yy = 2.0*self.kseg*self._D2/self._Sn if whiten else 2.0*self.kseg*self._D2
    
    def take_care_numerics(self, A):
        """ Utility function to take care of large values or nans
        """
        return np.nan_to_num(A, copy=True, nan=self._inf, posinf=self._inf, neginf=self._inf)

    def wishart(self, theta):
        """The Wishart likelihood.
        """                  
        Sn = self._Sn(theta)
        # L = - np.sum( self.kseg*( self._D2/Sn + self._nch*np.log(Sn)) ).real
        L = - np.sum( self.kseg*( self._D2/Sn + self._nch*np.log(Sn)), axis=1 ).real
        # L_E
        return self.take_care_numerics(L + self.const)
        