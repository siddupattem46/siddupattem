"""
Graph Builder - Creates adjacency matrix for STGNN based on city proximity
"""
import numpy as np
import pandas as pd
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import CITIES, CITY_COORDS


def haversine(lat1, lon1, lat2, lon2):
    """Compute great-circle distance in km."""
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def build_adjacency_matrix(cities=None, threshold_km=1500):
    """
    Build adjacency matrix where edge weight = exp(-dist/sigma).
    Cities within threshold_km are connected.
    """
    if cities is None:
        cities = CITIES
    n = len(cities)
    dist_matrix = np.zeros((n, n))
    for i, c1 in enumerate(cities):
        for j, c2 in enumerate(cities):
            if i == j:
                dist_matrix[i, j] = 0
            else:
                lat1, lon1 = CITY_COORDS[c1]
                lat2, lon2 = CITY_COORDS[c2]
                dist_matrix[i, j] = haversine(lat1, lon1, lat2, lon2)

    sigma = np.std(dist_matrix)
    adj = np.exp(-dist_matrix**2 / (2 * sigma**2))
    adj[dist_matrix > threshold_km] = 0
    np.fill_diagonal(adj, 0)
    return adj, dist_matrix, cities


def get_edge_list(adj, cities):
    """Return edge list for visualization."""
    edges = []
    n = len(cities)
    for i in range(n):
        for j in range(i+1, n):
            if adj[i, j] > 0:
                edges.append({
                    'source': cities[i],
                    'target': cities[j],
                    'weight': float(adj[i, j])
                })
    return edges


if __name__ == "__main__":
    adj, dists, cities = build_adjacency_matrix()
    print(f"Adjacency matrix shape: {adj.shape}")
    print(f"Number of edges: {(adj > 0).sum() // 2}")
    edges = get_edge_list(adj, cities)
    print(f"Edges: {len(edges)}")
