"""
Provide visualization tools for the analysis of stochastic
gravitational-wave components and Galactic binary resolvability
in LISA data. The module includes functions for plotting power
spectra, spectral templates, best-fit models, reconstructed
cosmological signals, resolved-source populations, MCMC walker
trajectories and posterior distributions. Dedicated routines compare
the reference and realistic cases in both the frequency and
parameter spaces, illustrating the changes in the stochastic floor
and the resulting reconstruction biases. The module also supports
parameter-grid visualizations, combined figures and automated
generation of plots across multiple cosmological injections.
"""
from GW_templates import *
from utilities import *
from manage_catalogues import *
import seaborn as sns

from scipy.stats import gaussian_kde
import gc

# from ldc.common.constants import SPEED_OF_LIGHT, GM_SUN, PARSEC, ASTRONOMICAL_YEAR
from scipy.ndimage import gaussian_filter1d
from glob import glob
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from tqdm import tqdm
from matplotlib.colors import LogNorm
from scipy.interpolate import RectBivariateSpline
from matplotlib.ticker import LogFormatterSciNotation
sci_fmt = LogFormatterSciNotation()

# corner plots
import corner
from chainconsumer import color_finder
from matplotlib.lines import Line2D
from matplotlib import gridspec
from chainconsumer import ChainConsumer, Chain, ChainConfig, PlotConfig
from chainconsumer.truth import Truth

lab_lisa       = 'LISA'
lab_lisa_astro = lab_lisa+'+astro'
lab_cosmo      = 'cosmo'
lab_lisa_astro_cosmo = lab_lisa_astro+'+'+lab_cosmo

sky = color_finder.ALL_COLOURS['sky'][4]
emerald = color_finder.ALL_COLOURS['emerald'][4]

# helper functions
def log_hist(data, num_bins=30,**kwargs):
    '''Helper function for pyplot
    to make a log-scale histogram.'''
    bins = np.logspace(np.log10(data.min()), 
                       np.log10(data.max()), 
                       num_bins)
    if isinstance(data,pd.Series):
        data.plot.hist(bins=bins,**kwargs)
    else:
        plt.hist(data,bins=bins,**kwargs)
    plt.xscale('log')

# total fit function
def plot_fit(fr, 
             file=None,
             sample=None, 
             ax=None,
             plotFull=True, 
             plotBG=False,
             **kwargs):
    '''Plot fit_func_fr(fr)'''
    if ax is None:
        ax = plt.gca()
    fit_func = fit_func_fr(fr)
    if sample is None:
        p = get_ML(file)['theta']
    else:
        p = sample.mean()
    ax.loglog(fr, fit_func(p), **kwargs)
    if plotBG:
        ax.loglog(fr, omega_from_pars(fr, 10**p[labelsBG]),
                  c='grey', lw=1)
        
def plot_sample(fr,sample,
                BG='auto',
               plotBG=False,
               **kwargs):
    fit_func = fit_func_fr(fr,BG)
    

# plot noise master function
# legend order
order  = [lab_lisa,lab_cosmo,
          lab_lisa_astro, 
          lab_lisa_astro_cosmo,
          lab_lisa_astro_cosmo+' (smooth)',
          'resolved GBs', 'resolved GBs (reference only)',
          'fit reference','fit realistic'
         ]
def plot_noise(file,ax=None,
               freq_win=[1e-4,2e-2],
               log_indices_num=1e4,
               h2Omega=True,
               labels=labels,
               show_noise=True,
               show_noBG_noise=False,
               show_smooth=False,
               show_smooth_cat=True,
               show_LISA=True,
               show_BG=True,
               show_pop=False,
               show_pop_compare=False,
               best_fit=None,
               sliceChain=[.5,1],
               sigma_smooth='auto',
               years=4, # observation time
               dt=15.,  # the cadence [sec]
               verbose=False,
               noise_kwargs={},
               noise_noBG_kwargs={},
               smooth_kwargs={},
               smooth_cat_kwargs={},
               pop_kwargs={},
               pop_compare_kwargs={},
               BG_kwargs={},
              ):
    '''Plot noise for any given .h5 file containing tdi information.
    Parameters
    ----------
    file: str or Path
        Path of the .h5 file containing noise as 'tdi' data.
    log_indices_num: int or None
        Size of frequency array to sub-sample, log-uniformly.
        If None, all the data is plotted (typically heavy).
    h2Omega: bool
        Whether to show data in h2Omega or AET units.
    show_BG_noise: bool
        If the relative file w/o BG is present, plot its noise.
    show_smooth: bool
        If True, compute the smooth curve with a gaussian filter
        and plot. 'sigma_smooth' determines the window.
    show_smooth_cat: bool or str
        If defined, extract and plot the smooth noise curve
        computed internally in gwg.
        Should be either 'Sr' for the smooth curve 'spec/Sr'
        or 'S' for the extrasmooth curve ('spec/S').
        The curve is extracted with 
        h5io.load_array(file,f'spec/{show_smooth_cat}')
    show_LISA: bool
        Show the LISA noise.
    show_BG: bool
        Show the BG injection.
    show_pop: bool
        Show the population.
    show_pop_compare: bool
        Attempt to compare the populations of reconstructed binaries
        w/ and w/o BG
    best_fit: bool
        Whether to display the best fit from the relative chain file.
        The file path is obtained with get_chain_file.
    '''
    # default kwargs
    noise_def      = dict(alpha=.6,lw=.5,zorder=0,color='tab:brown')
    noise_noBG_def = dict(alpha=.3,lw=.5,zorder=0,color='green')
    smooth_def     = dict(color='purple',label=lab_lisa_astro_cosmo+' (smooth)',lw=1,zorder=2)
    smooth_cat_def = dict(color='darkviolet',label=lab_lisa_astro_cosmo+' (smooth)',lw=1,zorder=2)
    pop_def        = dict(lw=.2,zorder=-1,color='0.7')
    pop_com_def    = dict(show_LISA=False,show_smooth_template=False,show_BG=False,zorder=-1)
    BG_def         = dict(color='grey',lw=1,label=lab_cosmo,zorder=3)
    noise_kwargs       = {**noise_def,**noise_kwargs}
    noise_noBG_kwargs  = {**noise_noBG_def,**noise_noBG_kwargs}
    pop_kwargs         = {**pop_def,**pop_kwargs}
    smooth_kwargs      = {**smooth_def,**smooth_kwargs}
    smooth_cat_kwargs  = {**smooth_cat_def,**smooth_cat_kwargs}
    pop_compare_kwargs = {**pop_com_def,**pop_compare_kwargs}
    BG_kwargs          = {**BG_def,**BG_kwargs}

    # axes
    if ax is None:
        ax = plt.gca()
        
    # get population file if .npy
    file_pop = get_pop_file(file) if str(file).endswith('.npy') else file
    
    # extract noise
    df = get_noise(file,
              freq_win=freq_win,
              log_indices_num=log_indices_num,
              years=years, # observation time
              dt=dt,  # the cadence [sec]
              h2Omega=h2Omega,
            )
    inds = df.Index
    f    = df.Frequency
    data = df.Amplitude
    Sn   = df.LISA
    
    # plot noise(s)
    xlim = ylim = None
    plt.xscale('log'); plt.yscale('log')
    if show_noise:
        ax.plot(f,data,label=lab_lisa_astro_cosmo,**noise_kwargs)
        xlim, ylim = plt.xlim(), plt.ylim() # freeze limits
    if show_noBG_noise:
        try:
            if isinstance(show_noBG_noise,str):
                file_noBG = show_noBG_noise
            else:
                file_noBG = get_file_noBG(file)
            data_noBG  = get_noise(file_noBG,
                  freq_win=freq_win,
                  log_indices_num=log_indices_num,
                  years=years, # observation time
                  dt=dt,  # the cadence [sec]
                  h2Omega=h2Omega,
                 )["Amplitude"].to_numpy().real
            ax.plot(f,data_noBG,label=lab_lisa_astro_cosmo,**noise_noBG_kwargs)
            xlim, ylim = plt.xlim(), plt.ylim() # freeze limits
        except:
            if verbose: print(f"File no BG not found")
    # optional plots
    if show_smooth:
        if sigma_smooth=='auto':
           sigma_smooth = min(500,int(len(f)/100))
        data_sm = gaussian_filter1d(data,sigma=sigma_smooth) # smoothed LISA+foreground
        ax.plot(f,data_sm,**smooth_kwargs)
        xlim, ylim = plt.xlim(), plt.ylim() # freeze limits
    if show_smooth_cat:
        if show_smooth_cat==True: show_smooth_cat='S'
        try:
            lisa = get_noise_model('SciRDv1', f)
            print(file_pop)
            S = h5io.load_array(file_pop,f'spec/{show_smooth_cat}',full_output=False)[0,inds].real
            ax.plot(f,S*aet2omega(f,lisa),**smooth_cat_kwargs)
        except:
            if verbose:
                print(f"Noise is not .h5 and/or does not contain smooth.")
    # if plt.gca.get_au:
    #     xlim, ylim = plt.xlim(), plt.ylim()   # fix to the noise plot range
    if show_LISA:
        ax.plot(f,Sn,color='k',label=lab_lisa, lw=1,zorder=1)
    if show_BG:  # add GW background if parameters in file
        try:
            BGpars    = get_BG_pars(file)
            ax.plot(f,omega_from_pars(f,BGpars),**BG_kwargs)
        except: pass
    if best_fit:
        file_inf  = get_chain_file(file)
        file_inf0 = get_file_noBG(file_inf)
        # kwargs_sample = dict(asSample=True,sliceChain=sliceChain,printSize=False,labels=labels)
        # sam, sam0     = [get_chain(f, **kwargs_sample) for f in (file_inf,file_inf0)]
        plot_fit(f, file_inf, ax=ax, zorder=10,
                 ls=(0, (2,2)),
                 label='fit realistic', lw=2, c=sky)
        # plot_fit(f, file_inf0, ax=ax, zorder=11,
        #          label='fit reference', lw=2, c=emerald,
        #          ls=(0, (2,2)))
    # populations
    if show_pop:
        pop = get_population(file_pop,minf3A2=1e-56)
        plot_population(pop,**pop_kwargs)
    if show_pop_compare:
        plotPopulation_compare(file_pop,**pop_compare_kwargs)
    
    # legend
    handles, labels = ax.get_legend_handles_labels()
    idx = [labels.index(name) for name in order if name in labels]
    ax.legend([handles[i] for i in idx], [labels[i] for i in idx], loc='lower left')
    
    # epilogue
    xlim = freq_win
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r'$f$ [Hz]')
    plt.ylabel(r'$h^2\Omega_\text{GW}$')
    plt.grid()

# residuals
def residual_smooth(f,sm,sm0,BGpars,logf=10.,ratio=False):
    if ratio:
        plt.plot(f,sm/sm0,label=r"$\frac{\text{realistic}}{\text{reference}}$")
    else:
        plt.plot(f,sm-sm0,label="realistic - reference")
    # plt.plot(BGpars.fp,1,'ro')
    plt.xscale('log')
    # plt.yscale('log')
    fp = BGpars.fp
    plt.xlim(fp/10**logf,fp*10**logf)
    # plt.ylim(-1e-9,1e-9)
    plt.axvline(fp,ls='--',c='k')
    plt.grid(which="both",)
    plt.legend()
    plt.title(title_BG(BGpars))

def plot_residual(file,logf=.1,size=2000,ratio=False):
    # extract info
    file_noBG  = get_file_noBG(file,)
    BGpars     = get_BG_pars(file)
    fp, A, rho = BGpars[['fp','A','rho']]
    freq_win = fp/3, fp*3
    
    # get noise data
    f, data, Sn = get_noise(file,freq_win=freq_win,log_indices_num=None)[["Frequency","Amplitude",lab_lisa]]
    f0, data0   = get_noise(file_noBG,freq_win=freq_win,log_indices_num=None)[["Frequency","Amplitude"]]
    
    size = 10000
    sm   = median_smooth(data,size)
    sm0  = median_smooth(data0,size)
    
    residual_smooth(f,sm,sm0,BGpars,logf=logf,ratio=ratio)

def plotOmegaCI(sample,ax=None,
                mean=True,mean_label=r'$<h^2\Omega_\mathrm{SGW}>$',
                aet=False,
                ci=None,instances=False,
                freq_window=None,freq_bins=300,**args):
    if ax is None:
        ax = plt.gca()
    if freq_window is None:
        freq_window = plt.xlim()
    ax.set_xscale('log')
    ax.set_yscale('log')
    fs     = np.logspace(np.log10(freq_window[0]),np.log10(freq_window[1]),freq_bins)
    lisa   = get_noise_model('SciRDv1', fs)
    params = 10**sample
    # 1. plot the Omega(f,pars_mean)
    if mean:
        pars = params.mean(axis=0)
        om = omega(fs,pars[0],pars[1],pars[2])
        if aet:
            om = om*omega2aet(fs,lisa)
        ax.plot(fs,om,label=mean_label,zorder=2,**args)
    # 2. plot a random subset of the chain
    if instances:
        sub_sample = params[np.random.choice(params.shape[0], instances)]
        for pars in sub_sample:
            om = omega(fs,pars[0],pars[1],pars[2])
            if aet:
                om = om*omega2aet(fs,lisa)
            ax.plot(fs,om,color='gray',alpha=.5,lw=.5,zorder=1)
    # 3. plot the omega with the confidence intervals
    if ci is not None: 
        # Compute Omega(x) for all sample
        # omegas = np.array([omega(fs, pars[0], pars[1], pars[2]) for pars in params])
        params = params[np.random.choice(params.shape[0],1000)]
        omegas = omega_2d(fs,params[:,0],params[:,1],params[:,2])
        if aet:
            omegas = omegas*omega2aet(fs,lisa)
        
        # Reshape into long format for Seaborn
        df = pd.DataFrame(omegas, columns=fs)
        df = df.melt(var_name="x", value_name="Omega")  # Reshape
        
        # Plot using Seaborn (Auto Confidence Interval)
        sns.lineplot(data=df, x="x", y="Omega", color="b", ax=ax,label=r"Median $\Omega$", errorbar=('ci',ci))
        ax.set_xlabel(r'$x$')
        ax.set_ylabel(r'$\Omega$')
        ax.set_title(r'$\Omega(x)$ with 90% Confidence Interval')
    ax.legend()



# --- posteriors -------------------------
def plot_walkers(sample,sample_noBG=None,parLogDict=labels,truths=None,
                temp=0,leaf=0,
                ax=None,figsize='auto',**args):
    '''Plot walkers vs time for each parameter from a given sample or file.'''
    if type(sample)==str:
        file = sample
        sample = get_chain(file,printSize=False,temp=temp,leaf=leaf)
        if sample_noBG=='auto':
            file_noBG   = get_file_noBG(file)
            sample_noBG = get_chain(file_noBG,printSize=False,temp=temp,leaf=leaf)
    if figsize=='auto':
        figsize = (5,.7*sample.shape[0])
    colors = plt.rcParams["axes.prop_cycle"]()
    if ax is None:
        fig, ax = plt.subplots(sample.shape[0],1,sharex=True,figsize=figsize)
    for i, s in enumerate(sample):
        c = next(colors)["color"]
        alpha = 1 if s.ndim==1 else .2
        ax[i].plot(s,**args,c=c,alpha=alpha)
        if sample_noBG is not None:
            ax[i].plot(sample_noBG[:,i],**args,c=c,alpha=alpha/2)
        if parLogDict is not None:
            ax[i].set_ylabel(parLogDict[i])
        if truths is not None:
            ax[i].axhline(truths[i],ls='--',c='gray')
        # ax[i].legend(parLogDict[i])
    return ax

def plot_posteriors(file, file_noBG='auto',
                    name='realistic',
                    name0='reference',
                    temp=0,
                    leaf=0,
                    select=None,
                    fig=None,
                    figsize='auto',
                    dpi=100,
                    sliceChain=[.5,1],
                    diagonal=True,
                    show_legend=True,
                    printError=True,
                    printSGW=False,
                    labels=labels,
                    tick_font_size=12,
                    label_font_size=12,
                    model='model_0',
                    smooth=1,
                    smooth1d=1,
                    levels=[0.393, 0.864],
                    fill_contours=True,
                    plot_datapoints=False,
                    max_n_ticks=3,
                    labelpad=0.2,
                    ):
    """Plot posterior distributions using corner."""
    # Extract samples
    samples = get_chain(
        file, temp=temp, leaf=leaf,
        sliceChain=sliceChain, asSample=True,
        printSize=False, labels=labels
    )
    
    fig_size = (16,16) if figsize=='auto' else figsize
    if select is not None:
        samples  = samples[labelsBG if select=='BG' else select]
        ncols    = 3 if select=='BG' else len(select)
        size     = round(1.6*ncols)
        fig_size = (size,size)

    # Parameter names and dimensionality
    par_labels = list(samples.columns)
    ndim = len(par_labels)

    # Truth values
    BG_pars = get_BG_pars(file, printSGW=printSGW)
    truths = pd.Series(dict(zip(labelsLISA, truths_LISA)))
    truths = log10(pd.concat([truths, BG_pars.rename(parLogDict)]))
    truths = truths.reindex(par_labels).values

    # Common corner settings
    kwargs = dict(
        labels=par_labels,
        show_titles=False,
        plot_datapoints=plot_datapoints,
        fill_contours=fill_contours,
        max_n_ticks=max_n_ticks,
        smooth=smooth,
        smooth1d=smooth1d,
        # hist_bin_factor=10,
        levels=levels,
        label_kwargs={'fontsize': label_font_size},
        labelpad=labelpad,
    )

    # Main posterior
    fig = corner.corner(
        samples.values,
        color=sky,
        truths=truths,
        truth_color='k',
        fig=fig,
        figsize=fig_size,
        **kwargs
    )

    # Optional second posterior
    has_noBG = False

    if file_noBG == 'auto':
        try:
            file_noBG = get_file_noBG(file)
        except Exception:
            print("Couldn't find file w/o BG")
            file_noBG = None

    if file_noBG is not None:
        try:
            samples_noBG = get_chain(
                file_noBG, temp=temp, leaf=leaf,
                sliceChain=sliceChain, asSample=True,
                printSize=False, labels=labels
            )

            samples_noBG = samples_noBG[par_labels]

            corner.corner(
                samples_noBG.values,
                fig=fig,
                color=emerald,
                **kwargs
            )

            has_noBG = True
            del samples_noBG

        except Exception as e:
            print(f"Missing file w/o BG: {e}")

    # Remove diagonal panels if requested
    if not diagonal and ndim > 1:
        axes = np.array(fig.axes).reshape((ndim, ndim))

        for i in range(ndim):
            axes[i, i].set_visible(False)

        # Reflow lower triangle into the available space
        gs = gridspec.GridSpec(
            ndim - 1, ndim - 1,
            figure=fig,
            wspace=0.05,
            hspace=0.05
        )

        for r in range(1, ndim):
            for c in range(r):
                axes[r, c].set_position(
                    gs[r - 1, c].get_position(fig)
                )

    # Tick and label formatting
    for ax in fig.axes:
        ax.tick_params(
            axis='both',
            labelsize=tick_font_size
        )
        # ax.locator_params(axis='both', nbins=max_n_ticks)

    # Legend
    if show_legend:
        handles = [
            Line2D([0], [0], color=sky, lw=2, label=name)
        ]

        if has_noBG:
            handles.append(
                Line2D([0], [0], color=emerald, lw=2, label=name0)
            )

        fig.legend(
            handles=handles,
            loc='upper right',
            bbox_to_anchor=(0.95, 0.95),
            frameon=False,
            fontsize=label_font_size
        )

    # move shift to axes labels
    fig.canvas.draw()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            offset = axis.get_offset_text()
            shift = offset.get_text()
    
            if shift:
                axis.set_label_text(
                    f"{axis.get_label_text()} {shift}" 
                    if '−' in shift
                    else f"{axis.get_label_text()} + {shift}"
                )
                offset.set_visible(False)

    if isinstance(fig, plt.Figure):
        # fig.set_size_inches(figsize)
        fig.set_dpi(dpi)
    del samples
    return fig

def plot_posteriors_chainconsumer(file,file_noBG='auto',
                    name='pre-subtraction',
                    name0='post-subtraction',
                    temp=0,
                    leaf=0,
                   select=None,
                    figsize=(16,16),
                   dpi=100,
                    sliceChain=[.5,1],
                   diagonal=True,
                   show_legend=True,
                    printError=True,
                    printSGW=False,
                    labels=labels,
                   tick_font_size=12,
                    label_font_size=12,
                    model='model_0',
                  ):
    '''Plot the posterior distribution from a given sample in a .h5 of .npy file.'''
    # extract samples
    samples = get_chain(file,temp=temp,leaf=leaf,sliceChain=sliceChain,asSample=True,printSize=False,labels=labels)
    if select is not None:
        if select == 'BG':
            samples = samples[labelsBG]
            # figsize = (10,10)
        else:
            samples = samples[select]
    
    # truth values
    BG_pars = get_BG_pars(file,printSGW=printSGW)
    
    # get the chain and plot:
    c = ChainConsumer()
    c.add_chain(Chain(samples=samples, name=name, kde=0.0,))
    truths = pd.Series(dict(zip(labelsLISA,truths_LISA)))
    truths = log10(pd.concat([truths,BG_pars.rename(parLogDict)])).to_dict()
    c.add_truth(Truth(location=truths))
    # find file with no GW
    if file_noBG is not None:
        if file_noBG == 'auto':
            try:
                file_noBG = get_file_noBG(file)
            except:
                print("Couldn't find file w/o BG")
                file_noBG = None
        try:
            samples_noBG = get_chain(file_noBG,temp=temp,leaf=leaf,
                                     sliceChain=sliceChain,asSample=True,printSize=False,labels=labels)
            if select is not None:
                if select=='BG':
                    samples_noBG = samples_noBG[labelsBG]
                else:
                    samples_noBG = samples_noBG[select]
            c.add_chain(Chain(samples=samples_noBG, name=name0, kde=0.0,))
            del samples_noBG
        except:
            print("Missing file w/o BG\n")
    
    c.set_plot_config(PlotConfig(plot_hists=diagonal,show_legend=show_legend,
                                 tick_font_size=tick_font_size,
                                label_font_size=label_font_size,
                                 spacing=0.0,
                                ))

    
    fig = c.plotter.plot(figsize=figsize,);
    fig.set_dpi(dpi)
    fig.subplots_adjust(
        left=0.12,
        right=0.95,
        bottom=0.12,
        top=0.95,
        wspace=0.05,
        hspace=0.05
    )
    
    # limit nr. of ticks
    axes = fig.get_axes()
    for ax in axes:
        ax.locator_params(axis='x', nbins=3) # Limit x-axis to max 4 major ticks
        ax.locator_params(axis='y', nbins=3) # Limit y-axis to max 4 major ticks

    del samples
    return fig

# --- combined -----------------------
def fig_to_rgba(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())
    return buf

def hstack_fig(fig1,fig2,dpi=150,title_left=None,title_right=None):
    img1 = fig_to_rgba(fig1)
    img2 = fig_to_rgba(fig2)
    
    fig, axs = plt.subplots(1, 2, figsize=(12, 6),dpi=dpi)
    
    axs[0].imshow(img1)
    axs[1].imshow(img2)
    
    # add titles
    if title_left:
        axs[0].set_title(title_left)
    if title_right:
        axs[1].set_title(title_right)

    # remove axes surrounding array image
    for ax in axs:
        ax.axis("off")
    
    plt.tight_layout()

def stack_figs(figs,dpi=150,figsize=None):
    figs = np.array(figs)
    
    # transform into array images
    imgs = np.empty(figs.shape, dtype=object)
    for idx in np.ndindex(figs.shape):
        imgs[idx] = fig_to_rgba(figs[idx])

    nrows, ncols = figs.shape
    fig, axs = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows), dpi=dpi,constrained_layout=False)
    
    for ax, img in zip(axs.flat, imgs.flat):
        ax.imshow(img,aspect='equal')
        ax.axis("off")
    
    plt.tight_layout()
    # return fig

def plot_noise_posterior(file_inf,
                         figsize=(6,6),
                         dpi=150,
                         freq_win=[2e-4,1e-2],
                         fr_num=300,
                         noise_dir='noises/',
                         xlim=None,
                         ylim=None,
                         titles=False,
                         font_size=12,
                         tick_size=10,
                         noise_kwargs={},
                         posterior_kwargs={},
                         ):
    """Plot noise and posteriors side-by-side in one figure."""

    noise_def = dict(show_pop_compare=True, best_fit=True)
    posterior_def = dict(sliceChain=[.5,1], select='BG')

    noise_kwargs = {**noise_def, **noise_kwargs}
    posterior_kwargs = {**posterior_def, **posterior_kwargs}

    # Get noise file
    file = get_noise_file(file_inf, noise_dir=noise_dir)

    # Single figure with two subfigures
    fig = plt.figure(figsize=(2*figsize[0], figsize[1]), dpi=dpi)
    sfNoise, sfPost = fig.subfigures(
        1, 2, width_ratios=[1, 1], wspace=0.0
    )

    # Noise plot
    ax = sfNoise.subplots()
    plot_noise(file, freq_win=freq_win, ax=ax, **noise_kwargs)

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    # Posterior plot
    plot_posteriors(
        file_inf,
        fig=sfPost,
        **posterior_kwargs
    )

    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(font_size)
        ax.yaxis.label.set_fontsize(font_size)
        ax.tick_params(axis='both', labelsize=tick_size)
    
        if ax.get_legend() is not None:
            for text in ax.get_legend().get_texts():
                text.set_fontsize(font_size)
    
    # Include figure-level and subfigure-level legends
    for f in (fig, sfNoise, sfPost):
        for legend in f.legends:
            for text in legend.get_texts():
                text.set_fontsize(font_size)

    if titles:
        sfNoise.suptitle('Noise')
        sfPost.suptitle('Posterior')

    return fig
    
def plot_posteriors_noise(file_inf,
                        figsize=(16,16),
                        sliceChain=[.5,1],
                        freq_window=[2e-4,1e-2],
                        fr_num=300,
                        plotSample=False,
                       ):
    '''Plot BG posterior + noise in the upper right corner (small).'''
    fig = plot_posteriors(file_inf,
               figsize=figsize,
               sliceChain=sliceChain,
                 select='BG',
              );
    # Add a new inset axes at the top right corner
    with plt.rc_context({"font.size":14}):
        topright = fig.add_axes([0.65, 0.65, 0.3, 0.3])
    
    # plot noise
    file = get_noise_file(file_inf)
    plot_noise(file,ax=topright,freq_window=freq_window) # plot Omega
    
    # plot fit functions
    fr       = np.logspace(log10(freq_window[0]),log10(freq_window[1]),fr_num)
    lisa     = get_noise_model('SciRDv1', fr)
    file_inf0     = get_file_noBG(file_inf)
    kwargs_sample = dict(asSample=True,sliceChain=sliceChain,printSize=False)
    sam, sam0     = [get_chain(f, **kwargs_sample) for f in (file_inf,file_inf0)]
    plot_fit(fr,sam, ax=topright,zorder=7,label='fit realistic')
    plot_fit(fr,sam0,ax=topright,zorder=7,label='fit reference',ls=(0,(5,5)),c='springgreen')
    if plotSample:
        Sn_model = noise_model(fr) # LISA noise
        S_fit_2d = lambda p: omega_2d_from_pars(fr, 10**p[:,:3])*omega2aet(fr,lisa) \
            + Sn_model(p[:,3:5]) \
            + foreground_2d_from_pars(fr, p[:,5:])
        p2d = get_chain(file_inf,**kwargs_sample)
        topright.loglog(fr,(S_fit_2d(p2d.values[::int(len(p2d)/10)])*aet2omega(fr,lisa)).T,alpha=.3,c='gray',)
    topright.legend()
    topright.set_title("Noise")
    return fig

def plot_posteriors_noise_full(file_inf,
                        figsize=(16,16),
                        sliceChain=[.5,1],
                        freq_window=[2e-4,1e-2],
                        fr_num=300,
                        plotSample=False,
                        labels=labels,
                        select=None,
                        best_fit=True,
                        show_pop_compare=True,
                        BG='auto',
                        n_BG_pars=3,
                        font_size=12,
                        tick_size=None,
                        legend_size=None,
                        noise_extent=(0.4, 0.4),
                        noise_margin=(0.04, 0.08),
                        legend_y=0.99,
                        labelpad=0.3,
                       ):
    """Plot full posteriors with an upper-right noise inset.

    noise_extent: (width, height) in figure fractions; a scalar sets both.
    noise_margin: (right, top) margins in figure fractions.
    Font sizes are in points. Large insets may overlap posterior panels.
    """
    tick_size = font_size if tick_size is None else tick_size
    legend_size = font_size if legend_size is None else legend_size
    width, height = (noise_extent, noise_extent) if np.isscalar(noise_extent) else noise_extent
    right, top = noise_margin
    if not (width > 0 and height > 0 and right >= 0 and top >= 0
            and width + right <= 1 and height + top <= 1):
        raise ValueError('Invalid noise_extent or noise_margin')

    fig = plot_posteriors(file_inf, figsize=figsize,
                          sliceChain=sliceChain, select=select, labels=labels,
                          tick_font_size=tick_size, label_font_size=font_size,
                         labelpad=labelpad,)
    fig.set_size_inches(*figsize)

    # Rebuild the posterior legend using its original handles and labels.
    for legend in list(fig.legends):
        handles = getattr(legend, 'legend_handles', None)
        if handles is None:
            handles = legend.legendHandles
        names = [text.get_text() for text in legend.get_texts()]
        legend.remove()
        fig.legend(handles, names, loc='upper center',
                   bbox_to_anchor=(0.4, legend_y), ncol=1,
                   frameon=False, fontsize=legend_size)

    # Anchor the inset to the upper-right of the figure.
    topright = fig.add_axes([1-right-width, 1-top-height, width, height])
    plt.sca(topright)  # plot_noise and plot_fit also use pyplot state

    # plot noise
    file = get_noise_file(file_inf)
    plot_noise(file,
               log_indices_num=None,
               ax=topright,
               freq_win=freq_window,
               best_fit=best_fit,
               labels=labels,
               show_pop_compare=show_pop_compare,
              ) # plot Omega
    
    if plotSample:
        fr = np.logspace(log10(freq_window[0]), log10(freq_window[1]), fr_num)
        lisa = get_noise_model('SciRDv1', fr)
        if BG == 'auto':
            BG = lambda f, p: omega_2d(f, *10**p[:, :n_BG_pars].T)
        Sn_model = noise_model(fr)
        idx_FG = n_BG_pars + 2
        S_fit_2d = lambda p: BG(fr, p) + (
            Sn_model(p[:, n_BG_pars:idx_FG])
            + foreground_vs_par_2d(fr, p[:, idx_FG:].T)
        ) * aet2omega(fr, lisa)
        kwargs_sample = dict(asSample=True, sliceChain=sliceChain, printSize=False)
        chain = get_chain(file_inf, labels=labels, **kwargs_sample)
        p2d = chain.sample(min(20, len(chain))).values
        topright.loglog(fr, S_fit_2d(p2d).T, alpha=.3, c='gray')

    topright.legend(fontsize=legend_size,loc='lower left')
    topright.set_title('')

    # Apply sizes to all text in both the corner plot and noise inset.
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(font_size)
        ax.yaxis.label.set_fontsize(font_size)
        ax.tick_params(axis='both', which='both', labelsize=tick_size)
        for axis in (ax.xaxis, ax.yaxis):
            axis.get_offset_text().set_fontsize(tick_size)
        for text in (ax.title, ax._left_title, ax._right_title, *ax.texts):
            text.set_fontsize(font_size)
        if ax.get_legend() is not None:
            for text in ax.get_legend().get_texts():
                text.set_fontsize(legend_size)
            ax.get_legend().get_title().set_fontsize(legend_size)
    for text in fig.texts:
        text.set_fontsize(font_size)
    return fig

def plotPosteriorsAll(files,ncols=4):
    # sort files by fp, A
    files.sort(key=lambda f: tuple(get_BG_pars(f)[['fp','A']])) # NB This modifies the input variable
    nrows = (len(files) + ncols - 1) // ncols
    
    # generate figures if not provided
    if isinstance(files[0],str):
        figs = []
        for f in tqdm(files):
            fig = plot_posteriors(f,figsize=(4,4),select='BG',diagonal=False,show_legend=False)
            figs.append(fig)
            plt.close(fig)
    else:
        figs = files
    
    # pad if needed and reshape into 2D array
    figs_2d = np.array(figs + [None]*(nrows*ncols - len(figs)))
    figs_2d = figs_2d.reshape(nrows, ncols)
    
    # display
    stack_figs(figs_2d)

def plot_all_corners(files_inf,ncols=4,plot_diagonal=False,wspace=0.01,hspace=0.01,ndim=3)->"plt.figure":
    '''Construct 8x4 grid of BG-parameter corner plots.'''
    from matplotlib import gridspec
    import corner
    from chainconsumer import color_finder
    
    # sort by fp (rows), then A (columns)
    files = sorted(files_inf,key=lambda f: tuple(get_BG_pars(f)[['fp','A']]))

    nrows   = -(len(files)//-ncols) # equivalent to ceil(len/ncols)
    fig     = plt.figure(figsize=(4*ncols,4*nrows))
    subfigs = fig.subfigures(nrows, ncols, wspace=wspace, hspace=hspace)
    
    sky     = color_finder.ALL_COLOURS['sky'][4]
    emerald = color_finder.ALL_COLOURS['emerald'][4]
    for i, (sf, file) in enumerate(zip(subfigs.flat, tqdm(files))):
        truths = np.log10(get_BG_pars(file).values)
        file_noBG = get_file_noBG(file)
        samples      = get_chain(file,sliceChain=[.5,1],asSample=True,printSize=False)[labelsBG].values
        samples_noBG = get_chain(file_noBG,sliceChain=[.5,1],asSample=True,printSize=False)[labelsBG].values 
        kwargs = dict(
            fig=sf,
            labels=None,
            show_titles=False,
            plot_datapoints=False,
            fill_contours=True,
            max_n_ticks=3,
            smooth=1,
            smooth1d=1,
            levels=[0.393, 0.864], 
        )
        corner.corner(
            samples,
            color=sky,
            truths=truths,
            truth_color='k',
            **kwargs
        )
        corner.corner(
            samples_noBG,
            color=emerald,
            **kwargs
        )

        # --- reflow the surviving off-diagonal axes to fill the subfigure ---
        if not plot_diagonal:
            # --- drop the diagonal (1D hist) panels ---
            diag_idx = [d * ndim + d for d in range(ndim)]      # [0, 4, 8]
            for idx in diag_idx:
                sf.axes[idx].set_visible(False)
            new_gs = gridspec.GridSpec(ndim - 1, ndim - 1, figure=sf, wspace=wspace, hspace=hspace)
            for r in range(1, ndim):
                for c in range(r):
                    ax = sf.axes[r * ndim + c]
                    ax.set_position(new_gs[r - 1, c].get_position(sf))
        
        # labels
        row = i // ncols
        col = i % ncols
        # label left column
        if col==0:
            for idx in [3,6]:
                ax = sf.axes[idx]
                ax.set_ylabel(labelsBG[{3:1,6:2}[idx]],size='xx-large')
                ax.yaxis.set_label_coords(-.45, 0.5)
        # label bottom row
        if row==nrows-1:
            for idx in [6,7,8]:
                ax = sf.axes[idx]
                ax.set_xlabel(labelsBG[{6:0,7:1,8:2}[idx]],size='xx-large')
                ax.xaxis.set_label_coords(0.5, -.45)
    return fig

# --- distances -----------------------
distrDict = {'wd':'Wasserstein distance',
             'js':'Jensen-Shannon divergence',
             'kl':'Kullback-Leibler divergence',
            'md':r'$\mathcal{D}_\text{cos}$',#'mean standardized deviation',
            'mb': 'Mahalonobis distance'
            }

def edges_from_centers(x):
    x = log10(x)
    dx0 = (x[1]-x[0])/2
    dx1 = (x[-1]-x[-2])/2
    return 10**np.concatenate([[x[0]-dx0],.5*(x[1:]+x[:-1]),[x[-1]+dx1]])
    
def plot_grid(dists, dist='md',
              refine=False,
              plotLISA=False, plotGal=False,
              mask_bad_truth=False,
              catalog_loss=None,
              cat_loss_color='#FF30AA',
              font_size=12,
              ylab=r'$h^2 \Omega_\text{GW}$',
              clab='auto',
              ax=None,
              **kwargs):

    # Center and edge coordinates
    x_centers = np.sort(dists['fp'].unique())
    y_centers = np.sort(dists['A'].unique())
    x = edges_from_centers(x_centers)
    y = edges_from_centers(y_centers)

    # Reshape z values to match the grid shape
    Z = dists.pivot(index='A', columns='fp', values=dist).values

    if refine and refine > 1:
        f_interp = RectBivariateSpline(y_centers, x_centers, Z)

        x_ref = np.logspace(
            np.log10(x_centers.min()),
            np.log10(x_centers.max()),
            len(x_centers) * refine
        )
        y_ref = np.logspace(
            np.log10(y_centers.min()),
            np.log10(y_centers.max()),
            len(y_centers) * refine
        )

        Z = f_interp(y_ref, x_ref)
        x = edges_from_centers(x_ref)
        y = edges_from_centers(y_ref)

    # Axes
    if ax is None:
        ax = plt.gca()

    # Plot with pcolormesh
    mesh = ax.pcolormesh(x, y, Z, shading='flat', **kwargs)

    ax.set_xscale('log')
    ax.set_yscale('log')

    # label settings
    clabel = distrDict[dist] if clab=='auto' else clab
    cbar   = ax.figure.colorbar(mesh, ax=ax, label=clabel,
                              fraction=0.047,pad=0.02,  # adjust colorbar size
                             )
    cbar.ax.tick_params(which='both', labelsize=font_size)
    cbar.ax.yaxis.label.set_fontsize(font_size)

    ax.set_xlabel(r'$f\ [Hz]$')
    ax.set_ylabel(ylab)
    ax.set_title(fr"$\rho=${sci_fmt(dists.rho.iloc[0])}")

    ax.tick_params(axis='both', which='both', labelsize=font_size)
    ax.xaxis.label.set_fontsize(font_size)
    ax.yaxis.label.set_fontsize(font_size)
    ax.title.set_fontsize(font_size)

    # Overlay gray mask
    if mask_bad_truth:
        Z_gray = dists.pivot(
            index='A', columns='fp', values='error'
        ).values

        Z_gray[Z_gray < 1.] = 1.

        ax.pcolormesh(
            x, y, Z_gray,
            cmap='gray',
            shading='auto',
            alpha=0.9
        )

    # Overlay number of lost CBGs
    if catalog_loss is not None:
        for _, row in catalog_loss.iterrows():
            ax.text(
                row.fp, row.A, f"{row.lost}",
                c=cat_loss_color,
                ha="center",
                va="center",
                rotation=45
            )

    # Include SNR curves
    xlims = ax.get_xlim()
    ylims = ax.get_ylim()

    if plotLISA:
        f, Sn = plotLISA
        ax.plot(f, Sn, c='k', label=lab_lisa)
        ax.set_xlim(xlims)

    if plotGal:
        f, Sr = plotGal
        ax.plot(f, Sr, c='purple', label=lab_lisa_astro_cosmo)
        ax.set_xlim(xlims)
        ax.set_ylim(ylims)

    if plotLISA or plotGal:
        ax.legend(fontsize=font_size,loc='upper left')
        
    return ax

# vector-bias plot 
def vectorLog(v,logFunc=np.log10):
    norm = np.linalg.norm(v,axis=0)
    # print(norm.shape,'\n',norm)
    return logFunc(norm+1)/norm*v

def myGrid(xmin=3e-4, xmax=5e-3, ymin=1e-10, ymax=1e-7,
           nx=7, ny=4, logScale=True, ax=None, **kwargs):

    if ax is None:
        ax = plt.gca()

    if logScale:
        space = np.logspace
        xmin, xmax, ymin, ymax = np.log10([xmin, xmax, ymin, ymax])
    else:
        space = np.linspace

    xgrid = space(xmin, xmax, nx)
    ygrid = space(ymin, ymax, ny)

    style = dict(color='lightgray', linewidth=0.8, zorder=0)
    style.update(kwargs)

    for x in xgrid:
        ax.axvline(x, **style)

    for y in ygrid:
        ax.axhline(y, **style)

def plot_vector_grid(distsVector,
                     logNorm=True,
                     logRho=False,
                     plotLISA=False,
                     plotGal=False,
                     ax=None,
                     font_size=12,
                     ylab=r'$h^2\Omega_\text{GW}$',
                     clab = r'$d_\rho$',
                     **kwargs):

    if ax is None:
        ax = plt.gca()

    # Extract coordinates and vectors
    d = distsVector
    x, y = d[['fp', 'A']].values.T
    u, v = d[['dfp', 'dA']].values.T

    if logNorm:
        u, v = vectorLog(np.array([u, v]))

    # Color
    c = d.drho
    if logRho:
        c = np.abs(c)
        c_norm = mpl.colors.LogNorm()
    else:
        c_norm = None

    # Plot
    quiv = ax.quiver(x, y, u, v, c, norm=c_norm, zorder=2, **kwargs)

    # Plot settings
    ax.set_xscale('log')
    ax.set_yscale('log')
    cbar = ax.figure.colorbar(quiv,
                              ax=ax, label=clab,
                              fraction=0.05,pad=0.02,  # adjust colorbar size
                             )
    cbar.ax.tick_params(which='both', labelsize=font_size)
    cbar.ax.yaxis.label.set_fontsize(font_size)
    
    # Grid
    myGrid(ax=ax)
    
    # Labels
    ax.set_xlabel('f [Hz]')
    ax.set_ylabel(ylab)

    # Range
    dv = 10**0.2
    ax.set_xlim(x.min()/dv, x.max()*dv)
    ax.set_ylim(y.min()/dv, y.max()*dv)

    # Sensitivity and foreground
    xlims = (2e-4, 8e-3)
    ylims = (1e-11, 1e-6)

    if plotLISA:
        f, Sn = plotLISA
        ax.plot(f, Sn, c='k', label=lab_lisa, zorder=1)

    if plotGal:
        f, Sr = plotGal
        ax.plot(f, Sr, c='purple', label=lab_lisa_astro_cosmo, zorder=1)

    if plotLISA or plotGal:
        ax.legend(loc='upper left',fontsize=font_size)

    ax.set_xlim(xlims)
    ax.set_ylim(ylims)

    ax.tick_params(axis='both', which='both', labelsize=font_size)
    ax.xaxis.label.set_fontsize(font_size)
    ax.yaxis.label.set_fontsize(font_size)
    ax.title.set_fontsize(font_size)

    return ax

## CGB population
def plot_population(cat,plotLISA=None,plotGal=None,
                   ax=None,group_by_source=False,
                   lw=.2,
                    verbose=False,
                   **kwargs):
    '''Plot a population of binaries given a catalog
    in pandas DataFrame format, or the corresponding file.
    '''
    if isinstance(cat,str):
        cat = get_population(cat,verbose=verbose)
    if ax is None:
        ax = plt.gca()
    if group_by_source:
        for i, group in cat.groupby('gb'):
            fp, p = group.Frequency, group.Amplitude
            ax.scatter(fp,strain2omega(fp,p,kind='instant'),label=i,s=1,lw=lw,
                      color={'vgb':'r','dgb':'b','igb':'g'}[i],
                       **kwargs,
                      )
    else:
        fp, p = cat.Frequency, cat.Amplitude
        ax.scatter(fp,strain2omega(fp,p,kind='instant'),s=1,lw=lw,**kwargs)
    if plotLISA is not None:
        f, Sn = plotLISA
        lisa = get_noise_model('SciRDv1', f)
        ax.loglog(f,aet2omega(f,lisa)*Sn,label=lab_lisa,color='k')
    if plotGal is not None:
        f, Sr = plotGal
        plt.plot(f,Sr,color='r',label='LISA+Galaxy',zorder=1)
    plt.xscale('log')
    plt.yscale('log')
    plt.grid()
    plt.legend(loc='upper left')
    plt.xlabel('f / Hz')
    plt.ylabel(r'$h^2\Omega_\text{GW}$')
    plt.xlim(1e-4,2e-2)
    plt.ylim(1e-13,1e-5)

def plotPopulation_compare(file,minf3A2=1e-56,
                           show_BG=True,
                           show_Fit=False,
                           show_LISA=True,
                           show_smooth_template=True,
                           **kwargs):
    '''Compare the populations of resolved binaries.'''
    # get intersection and complementaries
    inter_left_right = get_inters_and_compl_cats(file,minf3A2=minf3A2)
    # options
    opts = [
        dict(label='resolved GBs',color='.6'),
        dict(label='resolved GBs (reference only)',color='red',alpha=.5,lw=.8),
        dict(label='resolved GBs (realistic only)',color='green',lw=.8)
    ]
    # plot non-empty populations
    for pop, opt in zip(inter_left_right,opts):
        if len(pop)>0:
            plot_population(pop,**opt,**kwargs)
            
    # optional plots
    inters = inter_left_right[0]
    fmin, fmax = inters.Frequency.min(), inters.Frequency.max()
    # generate noise models
    f = np.logspace(log10(fmin),log10(fmax),300)
    if show_LISA:
        lisa = get_noise_model('SciRDv1', f)
        Sn   = lisa.psd(option='A', tdi2=False)
        plt.plot(f,Sn,c='k',label=lab_lisa,zorder=1)
    if show_smooth_template:
        fr, Sr = np.load('sample_smooth.npy')
        plt.plot(fr,Sr,color='purple',label='LISA+Galaxy',zorder=1)
    if show_BG:
        BGpars = get_BG_pars(file)
        plt.loglog(f,omega_from_pars(f,BGpars),color='grey',lw=1,label='injection')
    # to add in the next life
    # if showFit:
    #     file_inf = get_chain_file(file)
    #     sample = get_chain('/home/marco/LISA_data/sangriav2/resolved/scan8/backends/backend_fp_3.1e-03_A_1e-09_rho_0.01.h5',asSample=True)
    #     plot_fit(f,sample,ax=plt.gca(),plotBG=True,color='g',ls='--',label='fit')
    plt.xlim(fmin,fmax)
    plt.ylim(1e-12)

def make_smooth_noise(file,
                freq_win=None,#[1e-4,2e-2],
                sigma_smooth='auto',
               log_indices_num=1e5,
               h2Omega=True,
               years=4, # observation time
               dt=15.,  # the cadence [sec]
               verbose=False,
                plot=True,
              ):
    '''Create a smooth noise template from file.'''
    # extract noise
    tdi, df = h5io.load_array(file,'tdi')
    df = df['df']
    # tdi, _ = h5io.load_array(file_s,'sky/dgb/tdi') # might need this to plot raw data (LDC_sangria)
    
    # construct frequency array
    F = 1/(2*dt)
    f = np.arange(df, F, df)
    
    # frequency window
    if freq_win is None:
        freq_win = [df,F]
    fmin, fmax = freq_win
    
    # subset of indices
    if log_indices_num is not None:
        inds = log_indices(f,start=fmin,stop=fmax,num=log_indices_num)      
    else:
        inds = np.where((f>fmin) & (f<fmax))[0]
    f, tdi  = f[inds], tdi[:,inds]
    
    # lisa noise
    lisa = get_noise_model('SciRDv1', f) 
    Sn   = lisa.psd(option="A", freq=f) 
    
    # data (instr. + tdi)
    noise_noFG = generate_noise(Sn,df,verbose=verbose)
    noise = noise_noFG+tdi[0]
    data  = 2*df*np.abs(noise)**2
    if h2Omega:
        fac = aet2omega(f,lisa)
        Sn   *= fac
        data *= fac
        
    # plot noise(s)
    plt.xscale('log'); plt.yscale('log')
    if sigma_smooth=='auto':
       sigma_smooth = min(500,int(len(f)/100))
    data_sm = gaussian_filter1d(data,sigma=sigma_smooth) # smoothed LISA+foreground
    if plot:
        plt.plot(f,data,label=lab_lisa_astro_cosmo,)
        plt.plot(f,data_sm,label='smooth')
    return np.array([f, data_sm])
    
# -----------------------------------------------
# batch plots for all injections
def make_noise_plots(files,fig_dir='auto',overwrite=False):
    # define figure path
    scanDir = Path(files[0]).parent
    if fig_dir=='auto':
        fig_dir = scanDir/'figs'/'noises'
        fig_dir.mkdir(parents=True, exist_ok=True)      # make dir if doesn't exist
    # loop
    n = 0                                               # plots made
    for file in tqdm(files):
        fname = fig_dir/("".join(Path(file).stem.partition('fp_')[1:])+'.jpg')
        if overwrite or (fname not in glob(fig_dir+'*')):
            plot_noise(file,show_smooth_cat='S',show_smooth=False,show_pop_compare=True,)
            plt.grid()
            plt.savefig(fname,dpi=150,bbox_inches='tight')
            plt.close('all')
            n += 1
    print(f"Generated {n} noise plots")

def make_noise_posterior_plots(files_inf,
                               posteriorDir='auto',
                               overwrite=False,
                               ylim=(1e-15,2e-7),
                               noise_kwargs=dict(log_indices_num=1e5),
                               dpi=200,
                              ):
    kwargs_save = dict(bbox_inches='tight')
    # define posterior (and walkers) paths
    if posteriorDir=='auto':
        scanDir = Path(files_inf[0]).parents[1]
        posteriorDir = scanDir/'figs/posteriors'
        posteriorDir.mkdir(parents=True, exist_ok=True)

    # plot all posteriors
    p = 0
    for file in tqdm(files_inf):
        fname = str(posteriorDir/("".join(Path(file).stem.partition('fp_')[1:])+'.jpg'))
        if overwrite or (fname not in glob(posteriorDir+'*')):
            plot_noise_posterior(file,dpi=dpi,ylim=ylim,noise_kwargs=noise_kwargs)
            plt.savefig(fname,**kwargs_save)
            plt.close('all')
            p+=1
    print(f"Generated {p} posterior plots")

def make_walker_plots(files_inf,
                      walkDir='auto',
                      overwrite=False,
                      **kwargs,
                     ):
    kwargs_save = dict(dpi=150,bbox_inches='tight')

    if walkDir=='auto':
        scanDir = Path(files_inf[0]).parents[1]
        walkDir = scanDir/'figs/walkers'
        walkDir.mkdir(parents=True, exist_ok=True)

    # plot all walkers
    w = 0
    for file in tqdm(files_inf):
        fname  = str(walkDir/("".join(Path(file).stem.partition('fp_')[1:])+'.jpg'))
        if overwrite or (fname not in glob(walkDir+'*')):
            plot_walkers(file,**kwargs)
            plt.savefig(fname,**kwargs_save)
            plt.close('all')
            w+=1
    print(f"Generated {w} walker plots")

if __name__=='__main__':
    # folder = '/home/marco/LISA_data/sangriav2/resolved/scan7/infAllPars/backends/'
    folder  = '/home/mfinetti@UA.PT/LISA/LISA_data/sangriav2/resolved/scan_nes/backends/'
    # folder  = '/home/mfinetti@UA.PT/LISA/LISA_data/sangriav2/resolved/scan_plaw/backends/'
    key     = '*_rho_0.01*'
    exclude = ["_noBG"]
    files   = get_files(folder,key=key,exclude=exclude,verbose=True)
    # files   = [f for f in files if get_BG_pars(f).A>2.5e-10]
    
    # make_noise_posterior_plots(files_inf,overwrite=True)
    
    # make_walker_plots(files_inf,overwrite=overwrite)
    # deltaLabs = {l:r"$\Delta$"+parDict[l] for l in parDict.keys()}
    # distsV = pd.read_csv(folder+'vectorDistances.csv')
    # for file in tqdm(files):
    #     plot_residual(file)
    #     BGpars = get_BG_pars(file); fp = BGpars.fp
    #     mask   = (distsV[BGpars.index] == BGpars).all(axis=1)
    #     dvec   = distsV[mask][["dA","drho","dfp"]].iloc[0]
    #     yy = 1.25e-10
    #     for k in BGpars.keys():
    #         plt.text(1.2*fp,yy,f"{deltaLabs[k]} = {dvec['d'+k]:.2}")
    #         yy-=1e-11
    #     plt.ylim(-.3e-10,1.8e-10)
    #     plt.savefig(Path(folder)/f'figs/residuals/{str(Path(file).stem).replace('filtered_','')}.png')
    #     plt.close()

    # labels_pl  = labelsLISA_FG+[labelsBG[0]]
    # labels_pl_ = [labelsBG[0]]+labelsLISA_FG
    # fs = [2e-4,1e-2]
    # BG = lambda ff,p: 10**p[0]
    # for file in tqdm(files):
    #     file_noBG = get_file_noBG(file)
    #     c  = get_chain(file,asSample=True,labels=labels_pl)[labels_pl_]
    #     c0 = get_chain(file_noBG,asSample=True,labels=labels_pl)[labels_pl_]
    #     plot_posteriors_noise_full(file,labels=labels_pl);
    #     A = get_BG_pars(file).A
    #     plt.loglog(fs,np.full(2,A),label='injection')
    #     f = np.logspace(-4,-2)
    #     # plt.loglog(f,fit_func_fr(f,BG=BG,n_BG_pars=1)(c.sample(20)))
    #     for i, (_,ran) in enumerate(c.sample(20).iterrows()):
    #         plt.loglog(f,fit_func_fr(f,BG=BG,n_BG_pars=1)(ran.values),c='b',lw=.2,label='recon. realistic' if i==0 else None)
    #     for i, (_,ran) in enumerate(c0.sample(20).iterrows()):
    #         plt.loglog(f,fit_func_fr(f,BG=BG,n_BG_pars=1)(ran.values),c='g',lw=.2,label='recon. reference' if i==0 else None)
    #     plt.legend()
    #     plt.ylim(1e-12,5e-9)
    #     plt.savefig(Path(folder).parent/f'figs/posteriors/{str(Path(file).stem).replace('filtered_','')}.png',
    #                 dpi=150,bbox_inches='tight')

    plot_all_corners(files)
    plt.savefig(Path(folder).parent/'figs/posteriors/all_posteriors.png',bbox_inches='tight')


def plot_templates(lisa_pars,fg_pars,bg_pars,
                  coord_style = dict(color='gray',lw=1,ls='--'),
                  plot_coord=False,
                   freq_win=[2e-4,1e-2],
                   show_lisa=True,
                   show_fg=False,
                   show_lisa_fg=True,
                   show_bg=True,
                   show_tot=True,
                   lisa_fg_kwargs={},
                  ):
    lisa_fg_def    = dict(label=lab_lisa_astro_cosmo,zorder=2,c='purple')
    lisa_fg_kwargs = {**lisa_fg_def,**lisa_fg_kwargs}
    # extract params
    Sa,Si                      = lisa_pars
    log_A_fg,tilt,alpha,\
        log_fr1,log_fr2,log_kn = fg_pars
    A_bg,rho,fp                = bg_pars
    
    # frequencies
    fr   = np.logspace(log10(freq_win[0]),log10(freq_win[1]),1000)
    lisa = get_noise_model('SciRDv1', fr)
    fr1 = 10**log_fr1
    fr2 = 10**log_fr2
    kn  = 10**log_kn
    
    # Evaluate
    S    = noise_model(fr)([Sa,Si])
    S_ls = S*aet2omega(fr,lisa)
    S_fg = foreground(fr, log_A_fg, tilt, alpha, log_fr1, log_fr2, log_kn)*aet2omega(fr,lisa)
    S_om = omega(fr,A_bg,rho,fp)
    S_ls_fg = S_ls+S_fg
    
    A_fg = max(S_fg) # 10**log_A_fg*aet2omega(fr2,lisa)
    
    
    # Now S_fg is an array: foreground spectrum at your frequencies
    if show_lisa: plt.loglog(fr,S_ls,'k',label=lab_lisa)
    if show_fg  : plt.loglog(fr,S_fg,'darkorange',label='astro')
    if show_lisa_fg: plt.loglog(fr,S_ls_fg,**lisa_fg_kwargs)
    # plt.loglog(fr,nm([Sa,Si])+foreground(fr, log_A_fg, tilt, alpha, log_fr1, log_fr2, log_kn-2),'--',label=r'$f_k = 10^{-5}$')
    # plt.loglog(fr,nm([Sa,Si])+foreground(fr, log_A_fg, tilt, alpha, log_fr1, log_fr2, log_kn-7),':',label=r'$f_k = 10^{-10}$')
    if show_bg: plt.loglog(fr,S_om,label=lab_cosmo,c='gray')
    if show_tot: plt.loglog(fr,S_ls_fg+S_om,label='total',c=sky,ls='--',
               dashes=[3.,3.]
              )
    # characteristic frequencies
    S_f   = lambda f: (noise_model([f])([Sa,Si])+foreground(np.array([f]), log_A_fg, tilt, alpha, log10(fr1), log10(fr2), log10(kn)))*aet2omega(f,lisa)
    S_fr1 = S_f(fr1)
    S_fr2 = S_f(fr2)
    S_kn  = S_f(kn)

    # where fg intersects A_fg
    if plot_coord:
        if show_fg:
            f_Afg = fr[np.argmax(S_fg)]
        else:
            idx = np.where(np.diff(S_ls_fg > A_fg))[0][-2]
            f_Afg = fr[idx]
    
        # coordinates
        plt.vlines(fr1,ymin=0,ymax=S_fr1,**coord_style)
        plt.vlines(fr2,ymin=0,ymax=S_fr2,**coord_style)
        plt.vlines(kn,ymin=0,ymax=S_kn,**coord_style)
        plt.hlines(A_fg,xmin=0,xmax=f_Afg,**coord_style)
        # plt.text(kn/1.1,  f_ycoord, r'$f_k$', ha='center', va='top')
        # plt.text(fr1/1.1, f_ycoord, r'$f_1$', ha='center', va='top',)
        # plt.text(fr2/1.1, f_ycoord, r'$f_2$', ha='center', va='top',)
        df_ = 3
        f_ycoord = 1.3e-11
        plt.annotate(r'$f_1$',xy=(fr1, f_ycoord),xytext=(-df_, 0),textcoords='offset points',ha='right',c='grey')
        plt.annotate(r'$f_2$',xy=(fr2, f_ycoord),xytext=(-df_, 0),textcoords='offset points',ha='right',c='grey')
        plt.annotate(r'$f_k$',xy=(kn,  f_ycoord),xytext=(df_, 0),textcoords='offset points',ha='left',c='grey')
        plt.annotate(r'$A_\text{ast}$',xy=(f_Afg, A_fg),xytext=(df_, -3),textcoords='offset points',ha='center',va='top',c='grey')
        if show_bg:
            plt.hlines(A_bg,xmin=0,xmax=fp,**coord_style)
            plt.annotate(r'$A_\text{cos}$',xy=(fp, A_bg),xytext=(-6, -3),textcoords='offset points',ha='right',va='top',c='grey')
    # epilog
    plt.xlabel('f [Hz]')
    plt.ylabel(r'$h^2 \Omega_{GW}$')
    plt.legend(loc='lower right')
    # plot_noise(file,aet=True)
    plt.xlim(freq_win[0],freq_win[1])
    plt.ylim(7e-13,2e-9)
    ax = plt.gca()
    ax.set_box_aspect(1)