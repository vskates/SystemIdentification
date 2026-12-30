"""Verbatim functions from AIMotionLab-SZTAKI/orthogonal-augmentation at
6b5f3c6188a6de35905b622451dc8f2a8c2e95e7. See adjacent MIT license.
model_augmentation/utils.py and model_augmentation/augmentation_structures.py.
"""
import numpy as np
import torch

# Calculating the SVD of the training data-set for orthogonalization-based regularization
def calculate_orthogonalisation(sys, train_data, x_meas=False, mini_batch_size=None):
    # in:               | out:
    #  - x (Nd, Nx)     |  - cost
    #  - u (Nd, Nu)     |

    if x_meas:  # when y=x
        x = train_data.y
        u = train_data.u
    else:
        sys_data = sys.apply_experiment(train_data)
        if hasattr(sys_data, 'sdl'):
            for i in range(len(sys_data)):
                xi = sys_data[i].x
                ui = sys_data[i].u
                if i == 0:
                    x = xi[1:, :]
                    u = ui[1:, :]
                else:
                    x = np.vstack((x, xi[1:, :]))
                    u = np.vstack((u, ui[1:, :]))
        else:
            x = sys_data.x
            u = sys_data.u

    if mini_batch_size is not None:
        batch_strt = int(torch.rand(1) * (x.shape[0] - mini_batch_size))
        batch_end = batch_strt + mini_batch_size
        x = x[batch_strt:batch_end, :]
        u = u[batch_strt:batch_end, :]
    Matrix = sys.calculate_orth_matrix(x, u)
    U1, _, _ = torch.linalg.svd(Matrix, full_matrices=False)
    return U1, torch.tensor(x, dtype=torch.float), torch.tensor(u, dtype=torch.float)


class Penalty:
    def calculate_orthogonalisation(self, x, u, U1):
        # in:                   | out:
        #  - x (Nd, Nx)         |  - cost
        #  - u (Nd, Nu)         |
        #  - U1 (Nd*Nx, Ntheta) |

        x_net = self.calculate_xnet(x, u).view(U1.shape[0], -1)
        # orthogonal_components = U1 @ U1.T @ x_net
        # cost = self.orthLambda * torch.linalg.vector_norm(orthogonal_components)**2
        orthogonal_components = U1.T @ x_net
        cost = self.orthLambda * torch.linalg.vector_norm(orthogonal_components)**2
        return cost
