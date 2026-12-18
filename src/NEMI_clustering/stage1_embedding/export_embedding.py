# Script 1: Export embedding
# Adapted from https://github.com/arijeetdutta/dynamical_regimes.git

# Standard imports
import sys
import os
from datetime import datetime
import numpy as np; import pandas as pd

# Imports for scaling data
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
import umap

# Start timer for tracking execution time
now = datetime.now()
print("Process started at ", now.strftime("%H:%M:%S"))

# Get command line arguments
df = pd.read_csv(sys.argv[1]) # Input CSV file containing the data
ens = int(sys.argv[2]) # Ensemble member index
md = float(sys.argv[3]) # Minimum distance for UMAP
umap_nn = int(sys.argv[4]) # Number of neighbors for UMAP
sclr = sys.argv[5] # Scaler to use: 'MinMaxScaler' or 'StandardScaler'
outdir = sys.argv[6]   # User-defined output directory
metric = sys.argv[7] # Distance metric for UMAP

# Print configuration of the current run
print('Ensemble = '+str(ens))
print('UMAP param: min_dist = '+str(md))
print('UMAP param: n_neighbors = '+str(umap_nn))
print('UMAP param: metric = '+str(metric))
print(f'Using {sclr}')
print('Output dir = '+outdir)
os.makedirs(outdir, exist_ok=True)

print('-------- STARTING NEMI RUN ----------------')

# Scale data
df = np.asanyarray(df) 
if sclr=='MinMaxScaler':
    scaler = MinMaxScaler()
elif sclr=='StandardScaler':
    scaler = StandardScaler()
else:
    raise ValueError(f"Unknown scaler: {sclr}")

df_ = scaler.fit_transform(df)
print(f'Using {sclr}')
print(scaler)


# Function to apply UMAP embedding to data
def apply_umap(dfn, min_dist=0.1, n_neighbors=15, metric='euclidean', init ='spectral', random_state=None):

    """
    dfn - standardised dataframe/ndarray (n_samples,n_features)
    min_dist - minimum distance between points in the UMAP embedding
    n_neighbours - size of the local neighborhood used by UMAP to approximate the manifold structure
    metric - distance metric to use for UMAP ('euclidean' by default)
    init - starting configuration for UMAP embedding ('spectral' by default)
    random_state - random seed for UMAP initialization (set to ens number for reproducibility)
    """

    df_umap = umap.UMAP(
        min_dist = min_dist,
        n_components = 3, # reduce dimensions to 3D
        n_neighbors = n_neighbors,
        metric = metric,
        init = init,
        random_state = random_state
    ).fit_transform(dfn)


    return df_umap

# Construct output file path based on ensemble index and UMAP parameters
if ens in range(10):
    ofile1 = outdir+'/0'+str(ens)+'th_ensemble_min_dist_'+str(md)+'_n_neighbors_'+str(umap_nn)+'_metric_'+str(metric)
else:
    ofile1 = outdir+'/'+str(ens)+'th_ensemble_min_dist_'+str(md)+'_n_neighbors_'+str(umap_nn)+'_metric_'+str(metric)

# Check if the embedding file already exists, if not, compute and save it
if not os.path.exists(ofile1+'.npy'):
    print(f' {ofile1}  exporting ..')
    embeddings = apply_umap(dfn=df_, min_dist=md, n_neighbors=umap_nn, metric=metric, random_state=ens)
    np.save(ofile1, embeddings)
else:
    print(f' {ofile1}  exists!')

now = datetime.now()
print("Process finished at ", now.strftime("%H:%M:%S"))
