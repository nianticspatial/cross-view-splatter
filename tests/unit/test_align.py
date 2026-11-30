def test_align_trajectories():
    import math

    import numpy as np
    import torch

    from osmsplat.utils.align import align_a_to_b

    def generate_poses(n=10, rot_deg=2, trans_step=0.1):
        # Helper to generate a sequence of poses
        theta = math.radians(rot_deg)
        R_delta = torch.tensor(
            [
                [math.cos(theta), 0, math.sin(theta)],
                [0, 1, 0],
                [-math.sin(theta), 0, math.cos(theta)],
            ]
        )
        T_delta = torch.tensor([trans_step, 0, 0])  # Translate along X
        poses = [torch.eye(4)]

        for _ in range(n - 1):
            last_pose = poses[-1]
            R_new = last_pose[:3, :3] @ R_delta
            T_new = last_pose[:3, 3] + T_delta

            pose = torch.cat(
                [
                    torch.cat([R_new, T_new.unsqueeze(1)], dim=1),
                    torch.tensor([[0, 0, 0, 1]], dtype=torch.float),
                ],
                dim=0,
            )

            poses.append(pose)
        return torch.stack(poses)

    initial_poses = generate_poses(n=4)

    # scale
    target_poses = initial_poses.clone()
    target_poses[:, :3, 3] *= 1.5
    s, R, t = align_a_to_b(initial_poses, target_poses, return_srt=True)
    assert np.isclose(s, 1.5, atol=1e-2), "Scale factor mismatch"

    # translation
    target_poses = initial_poses.clone()
    target_poses[:, :3, 3] += torch.tensor([0.5, 0.0, 0.0]).unsqueeze(0)
    s, R, t = align_a_to_b(initial_poses, target_poses, return_srt=True)

    assert np.allclose(t.squeeze(), [0.5, 0.0, 0.0], rtol=1e-5, atol=1e-7), "Translation mismatch"

    # rotation
    target_poses = initial_poses.clone()
    theta = math.radians(10)
    target_poses[:, :3, :3] = (
        torch.tensor(
            [
                [math.cos(theta), 0, math.sin(theta)],
                [0, 1, 0],
                [-math.sin(theta), 0, math.cos(theta)],
            ],
            dtype=torch.float,
        )
        .unsqueeze(0)
        .repeat(target_poses.shape[0], 1, 1)
        @ target_poses[:, :3, :3]
    )

    s, R, t = align_a_to_b(initial_poses, target_poses, return_aligned=True, return_srt=True)
    # Umeyama can't align camera rotations, it only works on camera centers.
    assert np.allclose(R, np.eye(3)), "Rotation mismatch"


if __name__ == "__main__":
    test_align_trajectories()
