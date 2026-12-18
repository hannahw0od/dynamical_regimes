Purpose of these scripts:
- To export UMAP embeddings of the momentum budget. 

What is UMAP?
- UMAP is a dimensionality reduction method based on Reimannian geometry and algebraic topology
- UMAP uses approximations of a local manifold to construct a topological representation of high dimensional data
- Essentially UMAP enhances associations between data structures allowing relevant patterns to emerge more clearly and 
tuned to a chosen interest, resulting in improved clustering results 

How to use these scripts:
- `submit.sh` takes two arguments -> budget `csv` file and output directory where the UMAP embeddings will be saved
- Run by doing `bash submit.sh budget_file.csv outputdir`
- It sends jobs each exporting 5 realisations
- For the momentum budget on a T42 grid with 15 terms, each job takes around 15 minutes

Tuneable parameters:
- Three major parameters are used (check `run_embedding.sh`) -
    * preprocessor
    * umap minimum distribution (min_dist)
    * umap number of neighbors (n_neighbour)
    * umap metric
    * umap initialisation
- Preprocessor: 
    * How the input data is scaled 
    * MinMax (normalisation) - transforms values into a fixed range, usually [0, 1]
    * Standard scaler (standardisation) - transforms values such that they have a mean of 0 and standard deviation of 1
- UMAP minimum disitribtion:
    * Provides the minimum distance apart that points are allowed to be in the low dimensional representation
    * low min_dist - clumpier embeddings, useful for clustering or finer topological structure
    * high min_dist - sparser embeddings, focus of preservation of broad topological structure
- UMAP number of neighbours:
    * Constrains the size of the local neighbourhood UMAP looks at when learning the manifold of the data
    * Balance of local vs global structure in the data 
    * low n_neighbours - UMAP concentrates on local structure
    * large n_neighbours - UMAP looks at larger neighbourhoods for each point when estimating the manifold (loosing fine detail)
- UMAP metric:
    * How distance between data points is calculated in (original) high dimensional space
    * Distance is used to identify nearest neighbours and construct a graph representing local structure before projecting into low dimensional space
- Initialisation:
    * Starting position of data points in the low dimensional embedding before optimisation
    * UMAP iteratively adjusts positions after initialisation to preserve neighbourhood structure of original high dimensional data
    * spectral is the default
    * Other options are random, pca, and more
    * We use spectral as default but this can be changed in `export_embedding.py`

Parameters used in Dutta et al.
* preprocessor - StandardScaler
* min_dist = 0.0
* n_neighbours = 100
* metric = Euclidean
* init = spectral

Files:
budget file:
/home/users/hjwood/hwood/era5_budget_pentads/csv_coarse/era5_pentad_3deg_200hPa.csv

output directory:
/home/users/hjwood/hwood/dynamical_regimes_mydata/