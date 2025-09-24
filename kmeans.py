"""
This file implements the K-means clustering algorithm in Python, including functions for calculating Euclidean distance, computing centroids, and checking for convergence.
"""

import sys
import math
from symnmf import print_error, EPSILON , MAX_ITER

def euclidean_distance(p1, p2):
    """Compute Euclidean distance between two points.

    Parameters
    ----------
    p1, p2 : list[float]
        Coordinates of the two points.

    Returns
    -------
    float
        Euclidean distance.
    """
    return math.sqrt(sum((a - b)**2 for a, b in zip(p1, p2)))

def compute_centroid(points):
    """Compute centroid of a non-empty cluster of points.

    Parameters
    ----------
    points : list[list[float]]
        Points in the cluster.

    Returns
    -------
    list[float]
        The centroid coordinates.
    """
    d = len(points[0])
    n = len(points)
    return [sum(p[i] for p in points) / n for i in range(d)]

def has_converged(old_centroids, new_centroids, epsilon):
    """Check if centroids moved less than epsilon.

    Parameters
    ----------
    old_centroids, new_centroids : list[list[float]]
        Previous and current centroid positions.
    epsilon : float
        Threshold for convergence.

    Returns
    -------
    bool
        True if converged, else False.
    """
    for old, new in zip(old_centroids, new_centroids):
        if euclidean_distance(old, new) >= epsilon:
            return False
    return True

def kmeans(points, k, max_iter=MAX_ITER, epsilon=EPSILON):
    """Run k-means clustering.

    Parameters
    ----------
    points : list[list[float]]
        Input data points.
    k : int
        Number of clusters.
    max_iter : int, optional
        Maximum iterations. Defaults to MAX_ITER.
    epsilon : float, optional
        Convergence threshold. Defaults to EPSILON.

    Returns
    -------
    list[int]
        Cluster label per input point.
    """
    centroids = points[:k]  
    for _ in range(max_iter):
        clusters = [[] for _ in range(k)]
        point_labels = []
        for point in points: 
            distances = [euclidean_distance(point, centroid) for centroid in centroids]
            closest = distances.index(min(distances))
            clusters[closest].append(point)
            point_labels.append(closest)
        try:
            new_centroids = [
                compute_centroid(cluster) if cluster else centroids[i]
                for i, cluster in enumerate(clusters) 
            ]
        except Exception:
            print_error()
            
        prev_centroids = centroids
        centroids = new_centroids
        if has_converged(prev_centroids, centroids, epsilon):
            break
    return point_labels  

