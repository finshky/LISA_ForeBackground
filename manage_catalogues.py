"""
Provide utilities for managing astrophysical source catalogues and
their associated LISA TDI data in HDF5 format. The module supports
the extraction and counting of Galactic binary populations, including
detached, interacting and verification binaries, as well as source
selection based on amplitude, frequency and signal-to-noise ratio.
It also provides functions for merging independently processed
catalogues, summing their associated TDI signals and checking for
duplicate sources, facilitating the preparation and analysis of
large astrophysical populations.
"""
import numpy as np
import pandas as pd

# imports
import ldc.io.hdf5 as h5io
import numpy as np
from glob import glob
from pathlib import Path

# count sources
def count_sources(file,name='sky'):
    for source in h5io.load_array(file,name)[0]:
        cat_name = f"{name}/{source}/cat"
        print(f"{source:<5}{len(h5io.load_array(file,cat_name,full_output=False))}")

# --- extract data -------------
def get_population(file,
                  sources=['dgb','igb','vgb'],
                  maxSources=None,
                  minf3A2=False,
                  verbose=True,
                 ):
    '''Get the population of sources from file as a pandas DataFrame.
    'mbhb' sources are not included (non-monochromatic)
    By default, sources include:
    - dgb: detached galactic binaries
    - igb: interacting  "       "
    - vgb: verification "       "
    Parameters
    ----------
    maxSources: int, float or None
        the upper bound on the nr of sources per each category.
        Defaults to None (aka all sources)
    minf3A2: float or False
        a lower bound on f**3 * A**2, corresponding to h^2 Omega.
    '''
    from warnings import warn
    if isinstance(maxSources,float):
        maxSources = int(maxSources)
    if 'sky' in h5io.load_array(file)[0]:
        catDF = pd.DataFrame()
        for gb in sources:
            try:
                cat = h5io.load_array(file,f'sky/{gb}/cat',full_output=False,sl=slice(0,maxSources))
                cat = pd.DataFrame(cat)
                cat = cat[cat.Frequency**3*cat.Amplitude**2>minf3A2]
                cat['gb'] = gb
                n = len(cat)
                if verbose:
                    print(f"'{gb}':",n if n<1e5 else f"{cat.shape[0]:.1e}")
                catDF = pd.concat([catDF,cat])
            except:
                warn(f"No {gb} in catalog")
    else:
        cat = h5io.load_array(file,'cat',full_output=False)
        catDF = pd.DataFrame(cat)
        catDF = catDF[catDF.Frequency**3*catDF.Amplitude**2>minf3A2]
        n = len(cat)
        if verbose:
            print(f"{n} sources")
    return catDF

def filter_snr(cat,snr_thr):
    l0 = len(cat)
    cat = cat[cat["snr2"]>snr_thr**2]
    l = len(cat)
    print(f"{'':5}{l:<7}/{l0:<7} sources with SNR>{snr_thr} maintained")
    return cat

# merge catalogues function
def merge_catalogues(files,
                     save=True,
                     out_dir=None,
                     out_name='merged',
                     snr_thr=False,  # !!! careful: not sure to be consistent
                     check_duplicates=True,
                    ):
    files = sorted(files)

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
    
    # print(f"\n > Loading catalogue: {Path(files[0]).stem}")
    file = files[0]
    cats, units = h5io.load_array(file, 'cat')
    # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    #   Careful! This is MF's addition, not sure to be consistent
    if snr_thr:
        cats = filter_snr(cats,snr_thr)
    # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    tdi, tdi_attrs = h5io.load_array(file, 'tdi')
    print(f"📥 Loaded {Path(file).stem}")
    cats = [cats]

    # add other catalogues an TDI
    for fn in files[1:]:
        try:
            cat = h5io.load_array(fn, 'cat', full_output=False)[cat_fields] # temporary fix to merge different catalogues
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            #   Careful! This is MF's addition, not sure to be consistent
            if snr_thr:
                cat = filter_snr(cat,snr_thr)
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            cats.append(cat)
            # cat = h5io.load_array(fn, 'cat', full_output=False)
            tdi += h5io.load_array(fn, 'tdi', full_output=False)
            print(f"➕ Added {Path(fn).stem}")
            # cats = np.hstack([cats,cat])
            # print(f"✓ Stacked.")
            
        except:
            raise ValueError(f"❌ Couldn't load/add {Path(fn).name}! Skipping file.")
            continue
    cat = np.hstack(cats)
    print(f"✅ Catalogues merged")
    if save:
        print("📤 Saving...")
        if out_dir is None:
            out_dir  = Path(file).parent
        out_name = str(out_dir/out_name) + '.h5'
        h5io.save_array(out_name, cat, name="cat", mode='w', **units)
        h5io.save_array(out_name, tdi, name="tdi", mode='a', df=tdi_attrs['df'])
        print(f"✅ Saved to {out_name}")
    if check_duplicates:
        cat = pd.DataFrame(cat)[['Frequency','Amplitude']]
        dup = cat[cat.duplicated()]
        print(f"\n{len(dup)}/{len(cat)} duplicates in merged catalogue")
    return cat, tdi

def check_catalogue_duplicates(file,verbose=False):
    cat = pd.DataFrame(h5io.load_array(file,'cat',full_output=False))
    dup = cat[cat.duplicated()]
    if verbose:
        l = len(dup)
        if l>0:
            print(f"!! {l} duplicates in catalogue\n{file}\n")
        else:
            print(f"No duplicates in catalogue\n{file}\n")
    return dup

# run script (merge catalogues)
if __name__=="__main__":
    path  = '/home/mfinetti@UA.PT/LISA/LISA_data/sangriav2/tdi/'
    files = glob(path + 'sangria_years_4_dgb*')
    merge_catalogues(
            files=files,
            out_name='data_years_4_dgb',
            snr_thr=False
            )
    print(f"✅ Merging completed!")

