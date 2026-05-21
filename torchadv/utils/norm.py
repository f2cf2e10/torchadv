from __future__ import annotations

from abc import ABC, abstractmethod
import clarabel
from scipy import sparse
import torch
import numpy as np


class Norm(ABC):
    @staticmethod
    @abstractmethod
    def norm(x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Abstract class method")

    @staticmethod
    @abstractmethod
    def norm_dx(x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Abstract class method")

    @staticmethod
    @abstractmethod
    def dual(x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Abstract class method")

    @staticmethod
    @abstractmethod
    def dual_dx(x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Abstract class method")

    @staticmethod
    @abstractmethod
    def proj(x: torch.Tensor, x0: torch.Tensor, constraint: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Abstract class method")


class L1(Norm):
    @staticmethod
    def norm(x: torch.Tensor) -> torch.Tensor:
        return x.norm(1)

    @staticmethod
    def norm_dx(x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x)

    @staticmethod
    def dual(x: torch.Tensor) -> torch.Tensor:
        return Linf.norm(x)

    @staticmethod
    def dual_dx(x: torch.Tensor) -> float:
        return Linf.norm_dx(x)

    @staticmethod
    def proj(x: torch.Tensor, x0: torch.Tensor, constraint: torch.Tensor) -> torch.Tensor:
        N = len(x)
        P = sparse.csc_matrix(
            (np.ones(N), (range(N), range(N))), shape=(2*N, 2*N)).todense()
        _q = -2.0 * (x - x0).detach().numpy()
        q = np.concatenate([_q, np.zeros(N)])[:, None]
        I = sparse.eye(N, format='csc')
        Z = sparse.csc_matrix((N, N))
        A = sparse.bmat([[I, -I],
                         [-I, -I],
                         [Z, -I],
                         [np.zeros(N), np.ones(N)]], format='csc')
        b = np.concatenate(
            [np.zeros(3 * N), np.double(constraint.detach().numpy()[0])])
        m = P.size[0]
        n = A.size[0]
        cones = [clarabel.ZeroCone(m), clarabel.NonNegativeOrthant(n)]
        sol = clarabel.solve(2*P, q, A, b, cones=cones)
        return x0 + torch.from_numpy(np.array(sol['x'][0:N].T)[0])


class L2(Norm):
    @staticmethod
    def norm(x: torch.Tensor) -> torch.Tensor:
        return x.norm(2)

    @staticmethod
    def norm_dx(x: torch.Tensor) -> torch.Tensor:
        return x / L2.norm(x)

    @staticmethod
    def dual(x: torch.Tensor) -> torch.Tensor:
        return L2.norm(x)

    @staticmethod
    def dual_dx(x: torch.Tensor) -> torch.Tensor:
        return L2.norm_dx(x)

    @staticmethod
    def proj(x: torch.Tensor, x0: torch.Tensor, constraint: torch.Tensor) -> torch.Tensor:
        return x0 + (x - x0) / L2.norm(x - x0) * constraint


class Linf(Norm):
    @staticmethod
    def norm(x: torch.Tensor) -> torch.Tensor:
        return x.norm(float("inf"))

    @staticmethod
    def norm_dx(x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Not Implemented")

    @staticmethod
    def dual(x: torch.Tensor) -> torch.Tensor:
        return L1.norm(x)

    @staticmethod
    def dual_dx(x: torch.Tensor) -> torch.Tensor:
        return L1.norm_dx(x)

    @staticmethod
    def proj(x: torch.Tensor, x0: torch.Tensor, constraint: torch.Tensor) -> torch.Tensor:
        return x0 + torch.clip(x - x0, -constraint, constraint)
