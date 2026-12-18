# Copyright (c) 2023 Maike Sonnewald
# Modified from the original https://github.com/maikejulie/NEMI

import pandas as pd
import numpy as np

import umap
import pickle
import copy
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import OrderedDict
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import DBSCAN
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import radius_neighbors_graph

def apply_umap(dfn,n_clusters=9,min_dist=0.5,umap_neighbors=200, init = 'spectral'):

    """
    dfn - standardised dataframe/ndarray (n_samples,n_features)
    init - 'random' - to speed up? https://github.com/lmcinnes/umap/issues/37 - large spread across embeddings
    """

    print('UMAP: min_dist = '+str(min_dist))
    print('UMAP: n_neighbors = '+str(umap_neighbors))
    

    # print('embedding..')
    df_umap = umap.UMAP(min_dist=min_dist, n_components=3, n_neighbors=umap_neighbors, init = init).fit_transform(dfn)


    return df_umap

def find_connected_knn_graph(X,
        n_neighbors_start: int = 10,
        step: int = 10,
        max_neighbors: int = 200,
        include_self: bool = False):

    n_neighbors = n_neighbors_start
    while n_neighbors <= max_neighbors:

        A = kneighbors_graph(X, n_neighbors=n_neighbors, include_self=include_self,n_jobs=-1)
        n_components, labels = connected_components(A, directed=False)
        print(f"n_neighbors={n_neighbors} → connected components = {n_components}")
        if n_components == 1:
            print(f"Fully connected at n_neighbors = {n_neighbors}")
            return A, n_neighbors
        n_neighbors += step

    raise ValueError(f"Could not connect the graph with up to {max_neighbors} neighbors.")

def find_radius_neighbors_graph(X,r=1.5):
    return radius_neighbors_graph(X, radius=r, include_self=False)

def get_sorted_clusters(df_umap,n_clusters=9,
        check_connectivity=True,
        knn = True,
        radius_nbr=False,radius=1.5,
        hclust_neighbors=40,
        nbr_start=10,step=10,max_nbr=200):

    print('HCLUST: no of clusters = '+str(n_clusters))

    if check_connectivity and knn:
        print('using k-nearest neighbors')

        connectivity, used_neighbors = find_connected_knn_graph(df_umap,
                n_neighbors_start=nbr_start,
                step=step,
                max_neighbors=max_nbr
                )

        model = AgglomerativeClustering(linkage='ward', connectivity=connectivity,n_clusters=n_clusters)    
        clusters = model.fit_predict(df_umap)
        print(f"Clustering done with n_neighbors = {used_neighbors}")

    elif radius_nbr:

        print('using radius neighbors')
        connectivity = find_radius_neighbors_graph(df_umap,r=radius)
        model = AgglomerativeClustering(linkage='ward', connectivity=connectivity,n_clusters=n_clusters)    
        clusters = model.fit_predict(df_umap)
        print(f"Clustering done with n_neighbors = {used_neighbors}")

    elif check_connectivity == False:

        print('HCLUST: n_neighbors = '+str(hclust_neighbors))
        knn_graph = kneighbors_graph(df_umap, n_neighbors=hclust_neighbors, include_self=False)
        model = AgglomerativeClustering(linkage='ward', connectivity=knn_graph,n_clusters=n_clusters)    
        clusters = model.fit_predict(df_umap)

    # print('sorting..')
    
    # number of clusters (also the same as the label name in the agglomerated cluster dict)
    n_clusters = np.max(clusters)+1
    #  create a histogram of the different clusters
    hist,_ = np.histogram(clusters, np.arange(n_clusters+1))
    # clusters sorted by size (largest to smallest)
    sorted_clusters= np.argsort(hist)[::-1]
    # assign new labels where labels 0,...,k go in decreasing member size 
    new_labels = np.empty(clusters.shape)
    new_labels.fill(np.nan)
    for new_label, old_label in enumerate(sorted_clusters):
        new_labels[clusters == old_label] = new_label

    print('realisation finished')


    # q.put(new_labels)
    return new_labels




def get_clusters(df_umap,n_clusters=9,hclust_neighbors=40):


    print('HCLUST: n_neighbors = '+str(hclust_neighbors))
    print('HCLUST: no of clusters = '+str(n_clusters))

    # print('clustering..')
    knn_graph = kneighbors_graph(df_umap, n_neighbors=hclust_neighbors, include_self=False)
    model = AgglomerativeClustering(linkage='ward', connectivity=knn_graph,n_clusters=n_clusters)    
    clusters = model.fit_predict(df_umap)

    print('realisation finished')


    # q.put(new_labels)
    return clusters



def get_dbscan(df_umap,eps=0.5,min_samples=5, metric='euclidean'):


    print('DBSCAN: epsilon = '+str(eps))
    print('DBSCAN: min_samples = '+str(min_samples))

    # print('clustering..')

    model = DBSCAN(eps=eps, min_samples=min_samples,metric=metric).fit(df_umap)   
    clusters = model.labels_

    # # print('sorting..')
    
    # # number of clusters (also the same as the label name in the agglomerated cluster dict)
    # n_clusters = np.max(clusters)+1
    # #  create a histogram of the different clusters
    # hist,_ = np.histogram(clusters, np.arange(n_clusters+1))
    # # clusters sorted by size (largest to smallest)
    # sorted_clusters= np.argsort(hist)[::-1]
    # # assign new labels where labels 0,...,k go in decreasing member size 
    # new_labels = np.empty(clusters.shape)
    # new_labels.fill(np.nan)
    # for new_label, old_label in enumerate(sorted_clusters):
    #     new_labels[clusters == old_label] = new_label

    # print('realisation finished')

    return clusters


def nemi_func(dfn,n_clusters=9,min_dist=0.5,umap_neighbors=200,hclust_neighbors=40):
    """
    dfn - standardised dataframe/ndarray (n_samples,n_features)
    """

    print('UMAP: min_dist = '+str(min_dist))
    print('UMAP: n_neighbors = '+str(umap_neighbors))
    print('HCLUST: n_neighbors = '+str(hclust_neighbors))
    print('HCLUST: no of clusters = '+str(n_clusters))
    

    # print('embedding..')
    df_umap = umap.UMAP(min_dist=min_dist, n_components=3, n_neighbors=umap_neighbors).fit_transform(dfn)

        
    # print('clustering..')
    knn_graph = kneighbors_graph(df_umap, n_neighbors=hclust_neighbors, include_self=False)
    model = AgglomerativeClustering(linkage='ward', connectivity=knn_graph,n_clusters=n_clusters)    
    clusters = model.fit_predict(df_umap)

    # print('sorting..')
    
    # number of clusters (also the same as the label name in the agglomerated cluster dict)
    n_clusters = np.max(clusters)+1
    #  create a histogram of the different clusters
    hist,_ = np.histogram(clusters, np.arange(n_clusters+1))
    # clusters sorted by size (largest to smallest)
    sorted_clusters= np.argsort(hist)[::-1]
    # assign new labels where labels 0,...,k go in decreasing member size 
    new_labels = np.empty(clusters.shape)
    new_labels.fill(np.nan)
    for new_label, old_label in enumerate(sorted_clusters):
        new_labels[clusters == old_label] = new_label

    print('realisation finished')


    # q.put(new_labels)
    return df_umap,new_labels


# Finds clusters in different ensembles that has largest overlap with clusters in the base_label (ensemble 0 in this case)
# 

def assess_overlap(ensembles,lid=0,n_ens=50,max_clusters=None):

    import numpy as np

    base_id = lid
    base_labels = ensembles[base_id]
    compare_ids = [i for i in range(n_ens)]
    compare_ids.pop(base_id)

    num_clusters = int(np.max(base_labels) + 1)


    # if not pre-set, set max number of clusters to total number of clusters in the base
    if max_clusters is None:
        max_clusters = num_clusters

    sortedOverlap=np.zeros((len(compare_ids)+1, max_clusters, base_labels.shape[0]))*np.nan

    print(num_clusters, max_clusters)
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

    # majority vote
    aggOverlaps = np.nansum(sortedOverlap,axis=0)
    voteOverlaps = np.argmax(aggOverlaps,axis=0)

    # save clusters estimated from the ensemble
    return voteOverlaps

# Sorts clusters by area, 0 => largest ..

def sort_by_area(voteOverlaps):

    import numpy as np

    clusters = voteOverlaps
    # print('sorting..')
    # number of clusters (also the same as the label name in the agglomerated cluster dict)
    n_clusters = np.max(clusters)+1
    #  create a histogram of the different clusters
    hist,_ = np.histogram(clusters, np.arange(n_clusters+1))
    # clusters sorted by size (largest to smallest)
    sorted_clusters= np.argsort(hist)[::-1]
    # assign new labels where labels 0,...,k go in decreasing member size 
    new_labels = np.empty(clusters.shape)
    new_labels.fill(np.nan)
    for new_label, old_label in enumerate(sorted_clusters):
        new_labels[clusters == old_label] = new_label

    return new_labels


# Overlap with NEMI clusters


def overlap_with_nemi_clusters(voteOverlaps,ensembles):
   

    # base_labels = sort_by_area(voteOverlaps)
    base_labels = voteOverlaps
    dataVector=[ensembles[id] for id, nemi in enumerate(ensembles)]
    alist = []
    npts = len(ensembles[0])
    max_clusters = int(np.max(base_labels) + 1)
    summaryStats=np.zeros((max_clusters, max_clusters))

    for compare_cnt, compare_id in enumerate([i for i in range(len(ensembles))]):
        # grab clusters of ensemble member
        compare_labels= dataVector[compare_cnt]
    
        # go through each cluster in the base and assess the percentage overlap
        # for every cluster in the ensemble member (overlap / total coverage area) 
        for c1 in range(max_clusters): 
            # Initialize dummy array to mark location of the cluster for the base member
            data1_M = np.zeros(base_labels.shape, dtype=int)
            # mark where the considered cluster is in the member that is being used as the baseline
            data1_M[np.where(c1==base_labels)] = 1 # locations whuch are in the 'c1' cluster (in base_label) are marked 1, others are zero
            # # Count numer of entries [Why?] 
            summaryStats[0, c1]=np.sum(data1_M) # counts no of samples/locations that are 'c1' cluster as in base_label
    
            # go through each cluster
            # k = 0
            for c2 in range(max_clusters):
                # Initialize dummy array to mark where the cluster is in the comparison member
                data2_M = np.zeros(base_labels.shape, dtype=int) 
    
                # mark where the considered cluster is in the member that is being used as the comparison
                data2_M[np.where(c2==compare_labels)] = 1 # locations which are recognised as 'c2' cluster in one of the ensembles are marked 1
    
                # check locations that are marked, say, 0 th cluster in baseline (data1_M) are also marked 0th cluster in the other ensemble (compare_cnt)
                # find the overlap
    
                # Sum of flags where the two datasets of that cluster are both present
                num_overlap=np.sum(data1_M*data2_M)       # when overlap both marked same cluster 1 * 1 = 1, else 1 * 0 = 0' then count 1's, i.e., count overlaps
    
                #Sum of where they overlap
                num_total=np.sum(data1_M | data2_M)       
    
                #Collect the number that is largest of k and the num_overlap/num_total
                # k = max(k, num_overlap / num_total)       
                # summaryStats[c2, c1]=(num_overlap / num_total)*100 # Add percentage of coverage
                summaryStats[c2, c1] = num_overlap
    
                # print(summaryStats[c2, c1])    
                # summaryStats, for each ensembles (excluding base_labels, ens0 in this case) gives the amount of overlap between clusters in that ensemble and the base_labels
    
    
    
            # np.save('ens'+str(compare_id),summaryStats)
            overlap_df = pd.DataFrame(summaryStats)
            overlap_df.index.rename('ens'+str(compare_id),inplace=True)
            overlap_df['max_intersection'] = overlap_df.max(axis=1)
            overlap_df = overlap_df.astype('int')
            print(overlap_df.max_intersection.sum()/npts)
            # display(overlap_df)
            # store_summaryStats[compare_id] = overlap_df 
            #Clusters are already sorted by size
            # alist.append(overlap_df.max_intersection.sum()/2816)
            # alist[compare_cnt] = overlap_df.max_intersection.sum()/2816
            alist.append( overlap_df.max_intersection.sum()/npts)
    
        return alist

# Return sorted overlap for entropy calculation

def get_sortedOverlap(ensembles,id=0,n_ens=3,max_clusters=None):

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

    print(num_clusters, max_clusters)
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

def time_now():

    from datetime import datetime
    now = datetime.now()

    return now.strftime("%H:%M:%S")
