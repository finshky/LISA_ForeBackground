"""
Generate frequency-domain LISA data from astrophysical source catalogues
of the LISA Data Challenge (LDC). The script uses the gwg package and
FastGB waveform generator to compute the gravitational-wave signals
produced by Galactic binary populations in the A, E and T time-delay
interferometry (TDI) channels. Catalogue splitting is supported to
facilitate the processing of large populations and parallel execution.
The resulting TDI data and corresponding source catalogues are saved
in HDF5 format for subsequent analysis and bright-source subtraction.
"""
import numpy as np
import gwg, sys
import ldc.io.hdf5 as h5io
from ldc.lisa.noise import get_noise_model
import ldc.waveform.fastGB as fastGB
from ldc.common.constants import ASTRONOMICAL_YEAR
import argparse

# printing options
strLen = 40

years = 4.
duration = years * ASTRONOMICAL_YEAR # [sec]
dt = 15. # The cadence [sec]
df = 1/duration  # The frequency resolution
# TAG = "_res" # "_new_earth_pos"

GB = fastGB.FastGB(delta_t=dt, T=duration)

# Define the frequency vector depending on the duration
ndata = int(duration/dt)
if (ndata % 2)==0:              # Get the number of frequencies
    nfft = int((ndata/2)+1)
else:
    nfft = int((ndata+1)/2)

F    = df*nfft                 # make the positive frequency vector
fvec = np.arange(0, F, df)

# Choose some appropriate bounds in frequency
ind  = np.where(np.logical_and(fvec>=1e-4, fvec<=3e-2))
fvec = fvec[ind]

lisa_noise = get_noise_model('SciRDv1', fvec) # Get the noise model. 

cat_path = '/home/marco/LISA_data/sangriav2/'# 'catalogues/'
out_dir  = cat_path + 'tdi/'

cat_names = ['LDC2_sangria_training_v2.h5']
name      = 'sky/igb/cat'
start     = 0
end       = -1
tag       = '_igb'

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate data from .h5 catalogues. Splitting the catalogue is optional.")
    parser.add_argument("--start", required=False, type=int, default=start, help="Start index for catalogue splitting (defaults to 0)")
    parser.add_argument("--end", required=False, type=int, default=end, help="End index for catalogue splitting (defaults to -1)")
    args = parser.parse_args()
    start = args.start
    end   = args.end

    if start!=0:
        tag += f"_{start}-"
    if end!=-1:
        tag += f"_{end}"
    
    nstr = 20
    print("Input data:")
    print("".center(strLen,'-'))
    print(f"{'years':<{nstr}}: {years:.3}")
    print(f"{'duration':<{nstr}}: {duration:.3}")
    print(f"{'# data':<{nstr}}: {ndata}")
    print(f"{'dt':<{nstr}}: {dt:.3}")
    print(f"{'df':<{nstr}}: {df:.3}")
    print(f"{'len(fvec)':<{nstr}}: {len(fvec)}")
    
    # for cat_name in cat_names:
    #     cat_file = cat_path + cat_name
    #     print(f'>>> Now starting {cat_name} \n')
    #     try:
    #         cat, units = h5io.load_array(cat_file,name=name)
    #         cat = cat[start:end]
    #         print(f"✅ Loaded {cat_name} with size {cat.shape[0]} ({cat.nbytes/1024**3:.3} GB)")
    #         print("".center(strLen,':'))
    #         print(f"{'dataset "name"':<{nstr}}: {name}")
    #         print(f"{'dataset range':<{nstr}}: {start}-{end if end!=-1 else cat.shape[0]} {'(all)' if (start==0 and end==-1) else ''}")
    #         print(f"{'dataset tag':<{nstr}}: {tag}")
    #         print("".center(strLen,':')+"\n")
    
    #         # One can split the cat in several pieces to parallelize this call
    #         tdi, cat = gwg.generate_data(cat, lisa_noise, GB, T=duration, dt=dt, AET=True, oversample=1,gbgpu_available=False)
    #         print(f"✅ Generated data for {cat_name}")
    
    #         # Save the data
    #         h5io.save_array(out_dir + cat_name.rsplit('.', 1)[0] + tag + '.h5', cat, name="cat", mode='w', **units)
    #         h5io.save_array(out_dir + cat_name.rsplit('.', 1)[0] + tag + '.h5', tdi.to_array(), name="tdi", mode='a', df=tdi["A"].attrs['df'])
        
    #         del tdi, cat, units # Delete the data to save some memory
        
    #         print(f' >>> Finished {cat_name} \n\n\n')
    #     except Exception as er:
    #         print(f' >>> Did NOT finish{cat_name}! \n\n Error: [{er}]\n\n\n')
    
    ### multiple sources
    cat_name = cat_names[0]
    cat_file = cat_path + cat_name
    print(f'>>> Running {cat_name} \n')
    for source in h5io.load_array(cat_file,'sky')[0][1:]:
        print(f">> source: {source}")
        tag = f"_{source}"
        try:
            # extract catalog
            cat, units = h5io.load_array(cat_file,name=f"sky/{source}/cat",sl=slice(start,end))
            # print info
            print(f"✅ Loaded {cat_name} with size {cat.shape[0]} ({cat.nbytes/1024**3:.3} GB)")
            print("".center(strLen,':'))
            print(f"{'dataset range':<{nstr}}: {start}-{end if end!=-1 else cat.shape[0]} {'(all)' if (start==0 and end==-1) else ''}")
            print(f"{'dataset tag':<{nstr}}: {tag}")
            print("".center(strLen,':')+"\n")
    
            # One can split the cat in several pieces to parallelize this call
            tdi, cat = gwg.generate_data(cat, lisa_noise, GB, T=duration, dt=dt, AET=True, oversample=1,gbgpu_available=False)
            print(f"✅ Generated data for {cat_name}")
    
            # Save the data
            h5io.save_array(out_dir + cat_name.rsplit('.', 1)[0] + tag + '.h5', cat, name="cat", mode='w', **units)
            h5io.save_array(out_dir + cat_name.rsplit('.', 1)[0] + tag + '.h5', tdi.to_array(), name="tdi", mode='a', df=tdi["A"].attrs['df'])
        
            del tdi, cat, units # Delete the data to save some memory
        
            print(f' >>> Finished {cat_name} \n\n\n')
        except Exception as er:
            print(f' >>> Did NOT finish{cat_name}! \n\n Error: [{er}]\n\n\n')
            