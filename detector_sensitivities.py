"""
Provide semi-analytical peak-integrated sensitivity curves (PISCs)
for the space-based gravitational-wave detectors LISA, DECIGO and BBO.
The module evaluates the sensitivity curves through polynomial
parametrizations with detector-specific coefficients and exponents,
allowing for a straightforward comparison of detector sensitivities
to stochastic gravitational-wave signals.
"""
def polynomial(coeffs,exps=None,start=0):
    '''Return lambda polynomial function with coefficients 'coeffs'.
    If exps is not defined, use integer coefficients starting at 'start'. 
    
    Parameters
    ----------
    coeffs: iterable
        list of coefficients
    exps: iterable, optional
        If not 'None', use as exponents in the powers of the variable.
    start: integer, optional
        If exps is None, 
    
    Returns: lambda function
    If exps defined:
        lambda x: c[0]*x**exps[0] + c[1]*x**exps[1] + ...
    else:
        lambda x: c[0]*x**start + c[1]*x**(start+1) + ...
    '''
    if exps==None:
        return lambda x: sum(c*x**i for i, c in enumerate(coeffs,start=start))
    else:
        return lambda x: sum(c*x**i for i, c in zip(exps, coeffs))

def pisc(f,detector='lisa'):
    '''Semi-analytical peak-integrated sensitivity curves (PISC)
    for LISA, DECIGO and BBO. '''
    x = 1e3*f    # x in mHz units
    exps = None
    if detector=='lisa':
        coeffs = [3.58e-3, 3.26e-1, 1.20, 2.48, 2.85e-1, 1.81e-2, 1.50e-3]
        exps   = [-4,      -3,      -2,   -1,   1,       2,       3]
    elif detector=='decigo':
        coeffs = [3.82e-1, 2.26, 1.10e-3, 2.56e-6, 2.91e-8, 7.54e-12]
        exps   = [-4,      -1.5, 0,       1,       2,       3]
    elif detector=='bbo':
        coeffs = [1.77e-1, 1.06, 1.35e-4, 2.23e-6, 1.29e-9, 2.99e-12]
        exps   = [-4,      -1.5, 0,       1,       2,       3]
    else:
        raise ValueError("detector should be 'lisa', 'decigo' or 'bbo'.")
    return 1e-14*polynomial(coeffs, exps=exps, start=-4)(x)        # c(-4) x^-4 + c(-3) x^-3 + ...

# f = np.logspace(-5,1,100)
# for det in ['lisa','decigo','bbo']:
#     plt.loglog(f, pisc(f,detector=det),label=det)
# plt.grid()
# plt.legend()