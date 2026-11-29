import time
import numpy as np

from scipy.linalg import cho_factor, cho_solve

class GPIS:
    """Implicit null-space manifold implementation for the FR3 arm, using a Gaussian Process Implicit Surface (GPIS) representation of the null-space manifold."""

    def __init__(self,X,ell=0.5,sigma=1e-2):

        self.X = np.asarray(X)
        self.ell = ell
        self.sigma = sigma

        # start a timer to measure the time taken for the Cholesky factorization

        start_time = time.perf_counter()
        self.K = self.kernel(self.X,self.X)+ sigma**2*np.eye(len(X))

        self.L = cho_factor(self.K)
        self.alpha = cho_solve(self.L, np.ones(len(X)))

        self.fit_ms = (time.perf_counter() - start_time)*1e3

    def kernel(self,A,B):

        A,B= np.atleast_2d(A), np.atleast_2d(B)

        d2 = (A**2).sum(1)[:,None] + (B**2).sum(1)[None,:] - 2*A@B.T

        d2 = np.maximum(d2,0)

        return np.exp(-0.5*d2/self.ell**2)

    def phi(self,x):

        k = self.kernel(self.X,x)

        return k.T @ self.alpha

    def grad(self,q):
        
        k = self.kernel(self.X,q)

        dk = k/self.ell**2 * (self.X - q)

        return dk.T @ self.alpha

    def distance(self,x):

        p = np.clip(self.phi(x), 1e-300, None)

        return np.sqrt(np.maximum(0.0, -2*self.ell**2*np.log(p)))

    def variance(self,x):

        k = self.kernel(self.X,x)

        return 1.0 - (k * cho_solve(self.L, k)).sum(0)

    def project(self,q,n_steps=1):

        q = np.asarray(q, dtype=float).copy()
        for i in range(n_steps):
            g = self.grad(q)
            q = q + self.distance(q)[0] * g/np.linalg.norm(g)

        return q

    