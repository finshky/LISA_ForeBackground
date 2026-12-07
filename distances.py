"""
Quantify the differences between posterior distributions obtained
from the reference and realistic data sets. The module implements
several statistical measures, including standardized mean differences,
Wasserstein distance, Jensen-Shannon distance, Kullback-Leibler
divergence and a covariance-based Mahalanobis measure. These quantities
are used to characterize the bias in the reconstructed cosmological
parameters induced by changes in Galactic binary resolvability.
The module supports both individual-parameter and combined distance
measures, comparisons with injected parameter values, and batch
processing of posterior distributions across cosmological parameter
scans.
"""
import numpy as np, pandas as pd
import inspect
from tqdm import tqdm
from scipy.special import kl_div
from scipy.stats import entropy
from scipy.spatial.distance import mahalanobis as dist_mb
from scipy.stats import wasserstein_distance_nd as dist_wd
from scipy.spatial.distance import jensenshannon as dist_js
from scipy.stats import chi2
from GW_templates import *
from utilities import *

def filter_args(func,**kwargs):
    kwargs_func = set(inspect.signature(func).parameters)
    return {k: kwargs[k] for k in kwargs.keys() & kwargs_func}

def hd(p, q):
    """Hellinger distance between two probability distributions."""    
    # Avoid division by zero by setting zero-sum axes to uniform distribution
    # p_sums = p.sum(axis=-1, keepdims=True)
    # q_sums = q.sum(axis=-1, keepdims=True)
    # p = np.where(p_sums == 0, np.full_like(p, 1.0 / p.shape[-1]), p / p_sums)
    # q = np.where(q_sums == 0, np.full_like(q, 1.0 / q.shape[-1]), q / q_sums)
    
    # Compute Hellinger distance and return the mean
    return np.sqrt(0.5 * np.sum((p**.5-q**.5)**2))

distrDict = {'wd':'Wasserstein distance',
             'js':'Jensen-Shannon distance',
             'kl':'Kullback-Leibler divergence',
            'md':'mean standardized deviation',
            'mb': 'Mahalonobis distance'}

def distrDistance(file,distance='md',
                  file_noGW=None,
                  return_truth_dist=False,
                  norm=True,
                  log=True,
                  bins=10,
                  printDistance=False,printError=False,
                  printSize=False,
                  **kwargs):
    '''Distance of 2 distributions.
    
    Parameters:
    file: str
    distance: str
        - 'md': standardized mean difference, sqrt((μ1-μ2)/((σ1+σ2)/2))
        - 'wd': Wasserstein distance
        - 'js': Jansen-Shannon distance
        - 'hd': Hellinger distance
        - 'mb': Mahalonobis distance
        - 'truth': distances of both distributions from the truth values
    bins: int
        Number of bins, only for 'js' and 'hd' distances.
    
    '''
    # find file with no GW
    if file_noGW is None:
        try:
            file_noGW = get_file_noBG(file)
        except:
            if printError:
                print('File w/o pre-injection not found!')
            return None
    
    BG_pars = log10(get_BG_pars(file,printSGW=False))
    name = Path(file).stem
    # chains with shape (nsteps, ntemps, nwalkers, nleaves_max, ndim)
    kwargs_chain = filter_args(get_chain,**kwargs)
    # print({**locals()})
    sample  = get_chain(file,asSample=True,printSize=printSize,**kwargs_chain)[labelsBG].to_numpy()
    sample0 = get_chain(file_noGW,asSample=True,printSize=printSize,**kwargs_chain)[labelsBG].to_numpy()

    if not log:
        sample  = 10**sample
        sample0 = 10**sample0

    # different distances
    match distance:
        case 'md':
            mu   = np.mean(sample,axis=0)
            mu0  = np.mean(sample0,axis=0)
            std  = ((np.std(sample, axis=0)**2+np.std(sample0, axis=0)**2)/2)**.5 # (np.std(sample, axis=0)+np.std(sample0, axis=0))/2
            dist = (mu-mu0)/std # np.linalg.norm((mu - mu0) / std)
        case 'wd':
            dist = np.array([dist_wd(sample[:,i],sample0[:,i]) for i in range(sample.shape[1])])
        case 'js'|'kl':
            # make bins edges
            samplesMin = np.concatenate([sample,sample0]).min(axis=0)
            samplesMax = np.concatenate([sample,sample0]).max(axis=0)
            edges      = np.linspace(samplesMin,samplesMax,bins).T
            hist1, _ = np.histogramdd(sample, bins=edges, density=True)
            hist2, _ = np.histogramdd(sample0, bins=edges, density=True)
            p,q = hist1.flatten(), hist2.flatten()
            match distance:
                case 'js':
                    dist = dist_js(p,q,**filter_args(dist_js,**kwargs))
                case 'kl':
                    nonzero = (p > 0) & (q > 0)
                    p = p[nonzero]
                    q = q[nonzero]
                    dist = entropy(p,q,**filter_args(entropy,**kwargs))
            del edges, hist1, hist2, p, q
        case 'mb': # Mahalonobis distance
            cov1 = np.cov(sample, rowvar=False)
            cov2 = np.cov(sample0, rowvar=False)
            inv_cov = np.linalg.inv((cov1 + cov2) / 2)
            mb   = dist_mb(np.mean(sample,axis=0), np.mean(sample0,axis=0), inv_cov,**filter_args(dist_mb,**kwargs))
            dist = chi2.cdf(mb**2, df=sample.shape[1]) # normalize with percentile
        case 'truth': # distance from truths
            mu   = np.mean(sample,axis=0)
            std  = np.std(sample, axis=0)
            dist = (mu-BG_pars.to_numpy())/std

    # average?
    if norm:
        dist = np.linalg.norm(dist)
    # compute distance
    if printDistance:
        print(f"{distance}(p,q) = {dist:<10.4}")
    if return_truth_dist:
        m  = np.mean(sample,axis=0)
        m0 = np.mean(sample0,axis=0)
        return dist, np.abs((m - BG_pars)/BG_pars).mean(), np.abs((m0 - BG_pars)/BG_pars).mean()
    else:
        return dist

def edges_from_centers(x):
    x = log10(x)
    dx0 = (x[1]-x[0])/2
    dx1 = (x[-1]-x[-2])/2
    return 10**np.concatenate([[x[0]-dx0],.5*(x[1:]+x[:-1]),[x[-1]+dx1]])

distances = ['wd','js','kl','md','mb']
def distrDistances(files_inf,distances=distances,bins=100,logDist=False,printOut=False,**kwargs):
    dists = pd.DataFrame()
    for i, file in enumerate(tqdm(files_inf)):
        pars = get_BG_pars(file,printSGW=False)
        if i==0:
            if printOut:
                print("".join(f"{p:<10}" for p in pars.keys()) +
                      f"{'error':<10}{'error0':<10}" +
                      "".join(f"{d:<10}" for d in distances))
        # try:
        dists_ = list(np.array(distrDistance(file,distance=distances[0],bins=bins,return_truth_dist=True,**kwargs))[[1,2,0]])
        for d in distances[1:]:
            dists_.append(distrDistance(file,distance=d,bins=bins,**kwargs))
        dists_ = pd.Series(dists_, index=['error','error0']+distances)
        if logDist:
           dists_ = np.log10(dists_)
        pars = pd.concat([pars,dists_])
        dists = dists._append(pars, ignore_index=True)
        if printOut:
            print("".join(f"{p:<10.2}" for p in pars))
        # except:
        #     if printOut:
        #         print("".join(f"{p:<10.2}" for p in pars) + f"  {'-'}")
        #     break
    dists.sort_values(['rho','fp','A'],inplace=True)
    return dists

biasLabels = ['dA','drho','dfp']
def distrVectorDistances(files_inf,printOut=False,distance='md'):
    dists = pd.DataFrame()
    for i, file in enumerate(tqdm(files_inf)):
        pars = get_BG_pars(file,printSGW=False)
        if i==0:
            if printOut:
                print("".join(f"{p:<10}" for p in pars.keys()) +
                      "".join(f"{d:<10}" for d in biasLabels))
        # try:
        dists_ = distrDistance(file,distance=distance,norm=False,)
        dists_ = pd.Series(dists_, index=biasLabels)
        if logDist:
           dists_ = np.log10(dists_)
        pars = pd.concat([pars,dists_])
        dists = dists._append(pars, ignore_index=True)
        if printOut:
            print("".join(f"{p:<10.2}" for p in pars))
        # except:
        #     if printOut:
        #         print("".join(f"{p:<10.2}" for p in pars) + f"  {'-'}")
        #     break
    dists.sort_values(['rho','fp','A'],inplace=True)
    return dists


if __name__=='__main__':
    exclude   = ["noBG"]
    folder = '/home/mfinetti@UA.PT/LISA/LISA_data/sangriav2/resolved/scan_nes/backends/'
    # folder = '/home/marco/LISA_data/sangriav2/resolved/scan_nes/backends/'
    files = get_files(folder,'*.h5',exclude=['noBG'])

    # dists = distrDistances(files,sliceChain=[.5,1])
    # file_out = Path(folder).parent/'distances.csv'
    # dists.to_csv(file_out,index=False)
    
    dists = distrVectorDistances(files,)
    file_out = Path(folder).parent/'vectorDistances.csv'
    dists.to_csv(file_out,index=False)
    
    print(f"Distances saved to:\n{file_out}")
    