# Script 1 Export sorted cluster
import sys; import subprocess; import multiprocessing
sys.path.append('../../utils')
from pyutil import *
from nemi_func import *
import umap
import multiprocessing
from sklearn.preprocessing import StandardScaler
from numpy import array; from sklearn.cluster import KMeans; from sklearn import mixture
from sklearn import metrics; from sklearn.cluster import DBSCAN; from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
from scipy import signal, stats
import numpy as np; import pandas as pd
from datetime import datetime
import os

now = datetime.now()
print("Process started at ", now.strftime("%H:%M:%S"))


# get command line arguments
ens = int(sys.argv[1])
md = float(sys.argv[2])
umap_knn = int(sys.argv[3])

nc = int(sys.argv[4])
hclust_knn = int(sys.argv[5])
check_connectivity = False
sclr = sys.argv[6]

embeddings_dir = sys.argv[7]       
clusters_base_dir = sys.argv[8]    

print('Ensemble = '+str(ens))
print('No of clusters = '+str(nc))
print('UMAP param: min_dist = '+str(md))
print('UMAP param: n_neighbors = '+str(umap_knn))
print('HCLUST param: n_neighbors = '+str(hclust_knn))
print('pre-processor: '+sclr)
print('Embeddings dir: '+embeddings_dir)
print('Clusters base dir: '+clusters_base_dir)
print('-------- STARTING CLUSTERING ----------------')

# Output directory
outdir = os.path.join(clusters_base_dir, sclr, f"clusters_nclust{nc}")
os.makedirs(outdir, exist_ok=True)

# Input embeddings directory
datadir = os.path.join(embeddings_dir, sclr)

if ens in range(10):
    file = datadir+'/0'+str(ens)+'th_ensemble_min_dist_'+str(md)+'_n_neighbors_'+str(umap_knn)
else:
    file = datadir+'/'+str(ens)+'th_ensemble_min_dist_'+str(md)+'_n_neighbors_'+str(umap_knn)

print(f'embedding file is {file}.npy')
embeddings = np.load(file+'.npy')


if check_connectivity:

    if ens in range(10):
        ofile = outdir+'/0'+str(ens)+'th_ensemble_nclust_'+str(nc)+'_min_dist_'+str(md)+'_umap_neighbors_'+str(umap_knn)
    else:
        ofile = outdir+'/'+str(ens)+'th_ensemble_nclust_'+str(nc)+'_min_dist_'+str(md)+'_umap_neighbors_'+str(umap_knn)

else:

    if ens in range(10):
        ofile = outdir+'/0'+str(ens)+'th_ensemble_nclust_'+str(nc)+'_min_dist_'+str(md)+'_umap_neighbors_'+str(umap_knn)+'_hclust_neighbors_'+str(hclust_knn)
    else:
        ofile = outdir+'/'+str(ens)+'th_ensemble_nclust_'+str(nc)+'_min_dist_'+str(md)+'_umap_neighbors_'+str(umap_knn)+'_hclust_neighbors_'+str(hclust_knn)

print(f'output cluster file is {ofile}.npy')

if not os.path.exists(ofile+'.npy'):

    clusters = get_sorted_clusters(df_umap=embeddings,n_clusters=nc,check_connectivity=check_connectivity,
            hclust_neighbors=hclust_knn,nbr_start=50,step=50,max_nbr=400)
    # clusters = get_clusters(df_umap=embeddings,n_clusters=nc,hclust_neighbors=hclust_knn)
    # print('')

    np.save(ofile,clusters)

else:
    print('File exists!')

now = datetime.now()
print("Process finished at ", now.strftime("%H:%M:%S"))
