import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def find_top_k(query_features, dataset_features, k=3):

    similarities = cosine_similarity(
        [query_features],
        dataset_features
    )[0]

    top_indices = np.argsort(similarities)[::-1][:k]

    return top_indices, similarities