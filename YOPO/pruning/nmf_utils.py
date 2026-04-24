# pruning/nmf_utils.py

from sklearn.decomposition import NMF
import numpy as np

# Warnings are helpful for dubugging
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

def apply_nmf(W2D, n_components=7, iter=200):
    """
    Applies Non-negative Matrix Factorization to the given 2D weight matrix.
    
    Args:
        W2D (np.ndarray): The 2D weight matrix (non-negative).
        n_components (int): The number of components for NMF.
        iter (int): The maximum number of iterations for the solver.
        
    Returns:
        tuple: A tuple containing the factorized matrices W and H.
    """
    # model = NMF(n_components=n_components, init='random', solver='mu', max_iter=iter, random_state=0)
    model = NMF(n_components=n_components, init='random', random_state=0, max_iter=iter)
    
    W = model.fit_transform(W2D)
    H = model.components_
    # print("reconstruction_err", nmf.reconstruction_err_)
    # print("n_iter", nmf.n_iter_)
    return W, H
