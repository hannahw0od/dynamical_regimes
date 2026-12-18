import sys; import subprocess; import multiprocessing
sys.path.append('/home/users/duttaay/pyfuncs')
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


def _entropy(row,i=0):

    data = row['counts']
    L = sum(data)
    n = len(data)
    
    if n != 1:
        ress = 0
        for i in range(n):
            ress =  ress + (data[i]/L * np.log2(data[i]/L))
                            
    else:
                            
        ress = (data[i]/L * np.log2(data[i]/L))
    
    return ress*(-1)


def get_ent(df):

    df_c = pd.DataFrame(
        df.stack().groupby(level=0).apply(lambda x: np.unique(x, return_inverse=True, return_counts=True)[2])
    )
    df_c.columns = ['counts']
    df_c['entropy'] = df_c.apply(_entropy, axis=1)

    return df_c
    # ofile = 'data/sortedOverlap_half_land_'+str(n_ens)+'_ensembles_nclust_'+str(nc)+'_min_dist_'+str(md)+'_umap_neighbors_'+str(umap_knn)+'_hclust_neighbors_'+str(hclust_knn)+'.csv'
    # df_c.to_csv(ofile,index=False)


def get_overlap(ensembles,id=0,n_ens=3,max_clusters=None):

    import numpy as np

    base_id = id
    base_labels = ensembles[base_id]
    compare_ids = [i for i in range(n_ens)]
    compare_ids.pop(base_id)

    num_clusters = int(np.max(base_labels) + 1)


    # if not pre-set, set max number of clusters to total number of clusters in the base
    if max_clusters is None:
        max_clusters = num_clusters

    sortedOverlap=np.zeros((len(compare_ids)+1, max_clusters, base_labels.shape[0]))*np.nan

    # print(num_clusters, max_clusters)
    summaryStats=np.zeros((num_clusters, max_clusters))

    # compile sorted cluster data
    # TODO: add assert statement to make sure that the clusters have been sorted?


    # dataVector=[nemi.clusters for id, nemi in enumerate(self.nemi_pack) if id != base_id]
    dataVector=[ensembles[id] for id, nemi in enumerate(ensembles) if id != base_id]

    # loop over ensemble members, not including the base member
    for compare_cnt, compare_id in enumerate(compare_ids):
        # grab clusters of ensemble member
        compare_labels= dataVector[compare_cnt]

        # go through each cluster in the base and assess the percentage overlap
        # for every cluster in the ensemble member (overlap / total coverage area) 
        for c1 in range(max_clusters): 
            # Initialize dummy array to mark location of the cluster for the base member
            data1_M = np.zeros(base_labels.shape, dtype=int)
            # mark where the considered cluster is in the member that is being used as the baseline
            data1_M[np.where(c1==base_labels)] = 1 
            # # Count numer of entries [Why?] 
            summaryStats[0, c1]=np.sum(data1_M) 

            # go through each cluster
            # k = 0
            for c2 in range(num_clusters):
                # Initialize dummy array to mark where the cluster is in the comparison member
                data2_M = np.zeros(base_labels.shape, dtype=int) 

                # mark where the considered cluster is in the member that is being used as the comparison
                data2_M[np.where(c2==compare_labels)] = 1    

                # Sum of flags where the two datasets of that cluster are both present
                num_overlap=np.sum(data1_M*data2_M)       

                #Sum of where they overlap
                num_total=np.sum(data1_M | data2_M)       

                #Collect the number that is largest of k and the num_overlap/num_total
                # k = max(k, num_overlap / num_total)       
                summaryStats[c2, c1]=(num_overlap / num_total)*100 # Add percentage of coverage

            #Filled in 'summaryStatistics' matrix results of percentage overlaps

        usedClusters = set() # Used to mak sure clusters don't get selected twice
        #Clusters are already sorted by size
        
        sortedOverlapForOneCluster=np.zeros(base_labels.shape, dtype=int)*np.nan
        # go through clusters from (biggest to smallest since they are sorted)
        for c1 in range(max_clusters):  
            sortedOverlapForOneCluster=np.zeros(base_labels.shape, dtype=int)*np.nan
            #print('cluster number ', c1, summaryStats.shape, summaryStats[1:,c1-1].shape)

            # find biggest cluster in first column, making sure it has not been used
            sortedClusters = np.argsort(summaryStats[:, c1])[::-1]
            biggestCluster = [ele for ele in sortedClusters if ele not in usedClusters][0]

            # record it for later
            usedClusters.add(biggestCluster)

            # Initialize dummy array
            data2_M = np.zeros(base_labels.shape, dtype=int)

            # Select which country is being assessed
            data2_M[np.where(biggestCluster == compare_labels)]=1 # Select cluster being assessed

            sortedOverlapForOneCluster[np.where(data2_M==1)]=1
            sortedOverlap[compare_id, c1, :] = sortedOverlapForOneCluster

    # fill in the base entry in the sorted overlap
    for c1 in range(max_clusters):  
        sortedOverlap[base_id, c1, :] = 1 * (base_labels == c1)

    return sortedOverlap

def get_ent_for_all_params(lab,param_id=0,baselab_id=0,n_ens=50):

    """
    param_id - index for umap param combination
    baselab_id - ensemble index to use for baselabel
    """

    now = datetime.now()
    # print("base_label = "+str(baselab_id), now.strftime("%H:%M:%S"))

    labels = lab[param_id,:,:]
    sortedOverlap = get_overlap(labels,id=baselab_id,n_ens=n_ens)
    sortedOverlap_ = np.nan_to_num(sortedOverlap) # nan to zero
    df = pd.DataFrame(np.argmax(sortedOverlap_,axis=1)).T
    df = df.astype('int64')

    nc = int(lab.max()) + 1
    EntMax = nc * (-1) * (1/nc) * np.log2(1/nc) # theoretical maximum
    
    df_c = get_ent(df)
    ent_percentage = (df_c.entropy.mean() * 100)/EntMax
    df_ent =  pd.DataFrame({'base_label':[baselab_id],'mean_entropy':[ent_percentage]})


    # ff = pd.concat(df_ent, axis=0)
    # ff.set_index('base_label',inplace=True)
    # nkey = kk[id]
    # ff.to_csv('/rds/homes/d/duttaay/bridge/budget_clusters/half_land/data/'+str(nkey[0])+'_'+str(nkey[1])+'_mean_entropy.csv')
    # print(ff)


    return df_ent
