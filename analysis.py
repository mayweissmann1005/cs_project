"""
This file contains Python code for analyzing data, specifically for comparing the performance of SymNMF and K-means clustering algorithms using silhouette scores.
"""
import sys
from sklearn.metrics import silhouette_score
import symnmf
import kmeans
import numpy as np

def parse_cmd():
    """Parse command-line arguments for analysis.

    Expects: k filename

    Returns
    -------
    tuple[str, int]
        (filename, k)
    """
    if len(sys.argv) != 3:
        symnmf.print_error()

    try:
        k_val_float = float(sys.argv[1])
        if not k_val_float.is_integer():
            symnmf.print_error()
        k = int(k_val_float)
    except Exception:
        symnmf.print_error()
        
    filename = sys.argv[2]
    if k <= 0:
        symnmf.print_error()
    

    return filename, k

def symnmf_clustering(X, k):
    """Cluster data using SymNMF results.

    Parameters
    ----------
    X : list[list[float]]
        Input data matrix.
    k : int
        Number of clusters.

    Returns
    -------
    list[int]
        Cluster label per row in X.
    """
    try:
        H = symnmf.run_goal("symnmf", X, k)
    except Exception:
        symnmf.print_error()

    clusters = np.argmax(H, axis=1) 
    return clusters.tolist()

def main():
    filename, k = parse_cmd()
    X = symnmf.read_input_matrix(filename)
    if k >= len(X):
        symnmf.print_error()

    if not X:
        symnmf.print_error()

    try:
        symnmf_clusters = symnmf_clustering(X, k)
        kmeans_clusters = kmeans.kmeans(X, k)
        symnmf_score = silhouette_score(X, symnmf_clusters)
        kmeans_score = silhouette_score(X, kmeans_clusters)
    except Exception:
        symnmf.print_error()

    print(f"nmf: {symnmf_score:.4f}")
    print(f"kmeans: {kmeans_score:.4f}")

if __name__ == "__main__":
    main()





    