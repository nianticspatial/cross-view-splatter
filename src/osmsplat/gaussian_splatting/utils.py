from typing import Tuple

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor


# https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py
def quaternion_to_matrix(
    quaternions: Float[Tensor, "*batch 4"],
    eps: float = 1e-8,
) -> Float[Tensor, "*batch 3 3"]:
    """Converts a batch of quaternions to rotation matrices."""
    # Order changed to match scipy format!
    i, j, k, r = torch.unbind(quaternions, dim=-1)
    two_s = 2 / ((quaternions * quaternions).sum(dim=-1) + eps)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return rearrange(o, "... (i j) -> ... i j", i=3, j=3)


def build_covariance(
    scale: Float[Tensor, "*#batch 3"],
    rotation_xyzw: Float[Tensor, "*#batch 4"],
) -> Float[Tensor, "*batch 3 3"]:
    """Builds a covariance matrix from scale and rotation parameters."""
    scale = scale.diag_embed()
    rotation = quaternion_to_matrix(rotation_xyzw)
    return (
        rotation
        @ scale
        @ rearrange(scale, "... i j -> ... j i")
        @ rearrange(rotation, "... i j -> ... j i")
    )


def rgb_to_sh(rgb: Tensor) -> Tensor:
    """Converts from RGB values [0,1] to the 0th spherical harmonic coefficient"""
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


#
# def matrix_to_quaternion(R: Tensor, eps: float = 1e-8) -> Tensor:
#    """Convert rotation matrix to quaternion (wxyz convention)."""
#    # assumes R is orthonormal
#    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
#    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
#    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
#
#    t = m00 + m11 + m22
#
#    r = torch.zeros(R.shape[:-2] + (4,), device=R.device, dtype=R.dtype)
#
#    cond1 = t > 0
#    cond2 = (m00 >= m11) & (m00 >= m22)
#    cond3 = (m11 > m22)
#
#    # case 1
#    r[cond1, 0] = 0.5 * torch.sqrt(1.0 + t[cond1])
#    r[cond1, 1] = (m21[cond1] - m12[cond1]) / (4.0 * r[cond1, 0] + eps)
#    r[cond1, 2] = (m02[cond1] - m20[cond1]) / (4.0 * r[cond1, 0] + eps)
#    r[cond1, 3] = (m10[cond1] - m01[cond1]) / (4.0 * r[cond1, 0] + eps)
#
#    # case 2
#    r[~cond1 & cond2, 1] = 0.5 * torch.sqrt(1.0 + m00[~cond1 & cond2] - m11[~cond1 & cond2] - m22[~cond1 & cond2])
#    r[~cond1 & cond2, 0] = (m21[~cond1 & cond2] - m12[~cond1 & cond2]) / (4.0 * r[~cond1 & cond2, 1] + eps)
#    r[~cond1 & cond2, 2] = (m01[~cond1 & cond2] + m10[~cond1 & cond2]) / (4.0 * r[~cond1 & cond2, 1] + eps)
#    r[~cond1 & cond2, 3] = (m02[~cond1 & cond2] + m20[~cond1 & cond2]) / (4.0 * r[~cond1 & cond2, 1] + eps)
#
#    # case 3
#    r[~cond1 & ~cond2 & cond3, 2] = 0.5 * torch.sqrt(1.0 + m11[~cond1 & ~cond2 & cond3] - m00[~cond1 & ~cond2 & cond3] - m22[~cond1 & ~cond2 & cond3])
#    r[~cond1 & ~cond2 & cond3, 0] = (m02[~cond1 & ~cond2 & cond3] - m20[~cond1 & ~cond2 & cond3]) / (4.0 * r[~cond1 & ~cond2 & cond3, 2] + eps)
#    r[~cond1 & ~cond2 & cond3, 1] = (m01[~cond1 & ~cond2 & cond3] + m10[~cond1 & ~cond2 & cond3]) / (4.0 * r[~cond1 & ~cond2 & cond3, 2] + eps)
#    r[~cond1 & ~cond2 & cond3, 3] = (m12[~cond1 & ~cond2 & cond3] + m21[~cond1 & ~cond2 & cond3]) / (4.0 * r[~cond1 & ~cond2 & cond3, 2] + eps)
#
#    # case 4
#    r[~cond1 & ~cond2 & ~cond3, 3] = 0.5 * torch.sqrt(1.0 + m22[~cond1 & ~cond2 & ~cond3] - m00[~cond1 & ~cond2 & ~cond3] - m11[~cond1 & ~cond2 & ~cond3])
#    r[~cond1 & ~cond2 & ~cond3, 0] = (m10[~cond1 & ~cond2 & ~cond3] - m01[~cond1 & ~cond2 & ~cond3]) / (4.0 * r[~cond1 & ~cond2 & ~cond3, 3] + eps)
#    r[~cond1 & ~cond2 & ~cond3, 1] = (m02[~cond1 & ~cond2 & ~cond3] + m20[~cond1 & ~cond2 & ~cond3]) / (4.0 * r[~cond1 & ~cond2 & ~cond3, 3] + eps)
#    r[~cond1 & ~cond2 & ~cond3, 2] = (m12[~cond1 & ~cond2 & ~cond3] + m21[~cond1 & ~cond2 & ~cond3]) / (4.0 * r[~cond1 & ~cond2 & ~cond3, 3] + eps)
#
#    return r
#
# def decompose_covariance(cov: Tensor) -> tuple[Tensor, Tensor]:
#    """
#    Given covariance matrix (B,3,3), return scales (B,3) and quaternions (B,4).
#    Quaternion convention: wxyz.
#    """
#    # 1. Eigen-decomposition
#    eigvals, eigvecs = torch.linalg.eigh(cov)  # symmetric, so eigh
#
#    # 2. Sort eigenvalues (descending) for consistency
#    idx = torch.argsort(eigvals, descending=True)
#    batch_idx = torch.arange(eigvals.shape[0], device=cov.device).unsqueeze(-1)
#    eigvals = eigvals[batch_idx, idx]
#    eigvecs = eigvecs[batch_idx.unsqueeze(-1), :, idx.unsqueeze(-1)].transpose(-1, -2)
#
#    # 3. Scales
#    scales = torch.sqrt(torch.clamp(eigvals, min=0.0))
#
#    # 4. Rotation (ensure right-handed)
#    R = eigvecs.squeeze(-1)
#
#    det = torch.linalg.det(R)  # (B,)
#    mask = det < 0
#    if mask.any():
#        R[mask, :, 0] = -R[mask, :, 0]  # flip one axis to fix reflection
#
#    # 5. Quaternion
#    quat = matrix_to_quaternion(R)
#
#    return scales, quat


def matrix_to_quaternion(matrix: Float[Tensor, "*batch 3 3"]) -> Float[Tensor, "*batch 4"]:
    """
    Converts a batch of rotation matrices to quaternions in wxyz format.
    This implementation is robust against different matrix values and is adapted from
    the PyTorch3D library.

    Args:
        matrix: Rotation matrices of shape (*batch, 3, 3).

    Returns:
        Quaternions in wxyz format of shape (*batch, 4).
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid last 2 dimensions of matrix shape {matrix.shape}")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )

    t = m00 + m11 + m22

    # Use a series of masks to implement the branching logic
    mask_t_pos = t > 0
    mask_t_neg = ~mask_t_pos
    mask_m00_gt = (m00 > m11) & (m00 > m22)
    mask_m11_gt = m11 > m22

    # Pre-calculate all four cases
    # Case 1: t > 0
    q_w_pos = 0.5 * torch.sqrt(t + 1.0)
    s_pos = 0.5 / q_w_pos
    q_x_pos = (m21 - m12) * s_pos
    q_y_pos = (m02 - m20) * s_pos
    q_z_pos = (m10 - m01) * s_pos

    # Case 2: t <= 0 and m00 is the largest diagonal element
    s_00 = 0.5 * torch.sqrt(1.0 + m00 - m11 - m22)
    q_x_00 = s_00
    s_00_inv = 0.5 / s_00
    q_y_00 = (m01 + m10) * s_00_inv
    q_z_00 = (m02 + m20) * s_00_inv
    q_w_00 = (m21 - m12) * s_00_inv

    # Case 3: t <= 0 and m11 is the largest diagonal element
    s_11 = 0.5 * torch.sqrt(1.0 + m11 - m00 - m22)
    q_y_11 = s_11
    s_11_inv = 0.5 / s_11
    q_x_11 = (m01 + m10) * s_11_inv
    q_z_11 = (m12 + m21) * s_11_inv
    q_w_11 = (m02 - m20) * s_11_inv

    # Case 4: t <= 0 and m22 is the largest diagonal element
    s_22 = 0.5 * torch.sqrt(1.0 + m22 - m00 - m11)
    q_z_22 = s_22
    s_22_inv = 0.5 / s_22
    q_x_22 = (m02 + m20) * s_22_inv
    q_y_22 = (m12 + m21) * s_22_inv
    q_w_22 = (m10 - m01) * s_22_inv

    # Assemble the results using the masks
    q_w = torch.zeros_like(t)
    q_x = torch.zeros_like(t)
    q_y = torch.zeros_like(t)
    q_z = torch.zeros_like(t)

    q_w = torch.where(mask_t_pos, q_w_pos, q_w)
    q_x = torch.where(mask_t_pos, q_x_pos, q_x)
    q_y = torch.where(mask_t_pos, q_y_pos, q_y)
    q_z = torch.where(mask_t_pos, q_z_pos, q_z)

    mask_00 = mask_t_neg & mask_m00_gt
    q_w = torch.where(mask_00, q_w_00, q_w)
    q_x = torch.where(mask_00, q_x_00, q_x)
    q_y = torch.where(mask_00, q_y_00, q_y)
    q_z = torch.where(mask_00, q_z_00, q_z)

    mask_11 = mask_t_neg & ~mask_m00_gt & mask_m11_gt
    q_w = torch.where(mask_11, q_w_11, q_w)
    q_x = torch.where(mask_11, q_x_11, q_x)
    q_y = torch.where(mask_11, q_y_11, q_y)
    q_z = torch.where(mask_11, q_z_11, q_z)

    mask_22 = mask_t_neg & ~mask_m00_gt & ~mask_m11_gt
    q_w = torch.where(mask_22, q_w_22, q_w)
    q_x = torch.where(mask_22, q_x_22, q_x)
    q_y = torch.where(mask_22, q_y_22, q_y)
    q_z = torch.where(mask_22, q_z_22, q_z)

    return torch.stack([q_w, q_x, q_y, q_z], dim=-1)


def decompose_covariance(
    covariance: Float[Tensor, "*batch 3 3"],
) -> Tuple[Float[Tensor, "*batch 3"], Float[Tensor, "*batch 4"]]:
    """
    Decomposes a covariance matrix into scale and rotation components.
    The covariance matrix is defined as `Cov = R @ S @ S.T @ R.T`, where S is a
    diagonal matrix of scales. This function is the inverse of `build_covariance`.

    Args:
        covariance: A batch of 3x3 covariance matrices.

    Returns:
        A tuple containing:
        - scales: A batch of 3D scale vectors.
        - rotations: A batch of quaternions in wxyz format.
    """
    # Eigendecomposition
    # Covariance is symmetric, so we can use eigh
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)

    # Ensure eigenvalues are non-negative to avoid NaNs
    # This also helps with numerical stability
    clamped_eigenvalues = torch.clamp(eigenvalues, min=1e-8)

    # The scales are the square root of the eigenvalues
    scales = torch.sqrt(clamped_eigenvalues)

    # The eigenvectors form the rotation matrix
    rotation_matrix = eigenvectors

    # The matrix of eigenvectors can sometimes represent a reflection (det=-1)
    # instead of a proper rotation (det=+1). We correct this by flipping the
    # sign of the eigenvector corresponding to the smallest eigenvalue.
    # This flips the determinant to +1 while keeping the covariance matrix unchanged.

    # Create a diagonal matrix F to perform the flip. F is mostly identity,
    # but has a -1 on the diagonal for the smallest eigenvalue's axis if det < 0.
    F = torch.diag_embed(torch.ones_like(scales))

    # Find where determinant is negative
    det_neg_mask = torch.linalg.det(rotation_matrix) < 0

    # Find index of smallest eigenvalue for all items in batch
    min_eig_idx = torch.argmin(eigenvalues, dim=-1)

    # For each item in the batch, get its batch index
    batch_indices = torch.arange(F.shape[0], device=covariance.device)

    # For rows where det is negative, set the diagonal element at min_eig_idx to -1
    F[batch_indices[det_neg_mask], min_eig_idx[det_neg_mask], min_eig_idx[det_neg_mask]] = -1.0

    # Apply the correction: R' = R @ F
    corrected_rotation_matrix = rotation_matrix @ F

    # Convert the corrected rotation matrix to a quaternion
    rotations = matrix_to_quaternion(corrected_rotation_matrix)

    return scales, rotations
