"""From YiboFrankZhou/Scalable-PEM-MHE at 9b5911b6f52a2391806520b1cc01ded0253609b0.
gradients.py, unchanged batched solver. See adjacent MIT license."""
import torch

def solve_block_tridiagonal_batch(X, Y, Z, b):
    """Forward elimination followed by backward substitution in K lambda = b."""
    N = len(X)-1
    diagonal, rhs = [X[0]], [b[0]]
    for k in range(1, N+1):
        gain = torch.linalg.solve(diagonal[k-1], Y[k-1])
        previous_rhs = torch.linalg.solve(diagonal[k-1], rhs[k-1].unsqueeze(-1))
        diagonal.append(X[k]-Z[k-1]@gain)
        rhs.append(b[k]-(Z[k-1]@previous_rhs).squeeze(-1))
    adjoint = [None]*(N+1)
    adjoint[N] = torch.linalg.solve(diagonal[N], rhs[N].unsqueeze(-1)).squeeze(-1)
    for k in reversed(range(N)):
        corrected_rhs = rhs[k]-(Y[k]@adjoint[k+1].unsqueeze(-1)).squeeze(-1)
        adjoint[k] = torch.linalg.solve(diagonal[k], corrected_rhs.unsqueeze(-1)).squeeze(-1)
    return torch.cat(adjoint, dim=-1)


