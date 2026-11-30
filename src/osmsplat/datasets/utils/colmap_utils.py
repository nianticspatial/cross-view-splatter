from pathlib import Path

import cv2
import numpy as np
from pycolmap import CameraModelId, Reconstruction


def read_binary_depth_colmap(path):
    with open(path, "rb") as fid:
        width, height, channels = np.genfromtxt(
            fid, delimiter="&", max_rows=1, usecols=(0, 1, 2), dtype=int
        )
        fid.seek(0)
        num_delimiter = 0
        byte = fid.read(1)
        while True:
            if byte == b"&":
                num_delimiter += 1
                if num_delimiter >= 3:
                    break
            byte = fid.read(1)
        array = np.fromfile(fid, np.float32)
    array = array.reshape((width, height, channels), order="F")
    return np.transpose(array, (1, 0, 2)).squeeze()


def read_colmap_data_depth(colmap_path: Path, factor: int = 1):
    manager = Reconstruction(colmap_path)

    # Extract extrinsic matrices in world-to-camera format.
    imdata = manager.images
    w2c_mats = []
    camera_ids = []
    K_mats = []
    params_list = []
    Ks_dict = dict()
    params_dict = dict()
    imsize_dict = dict()  # width, height
    mask_dict = dict()
    bottom = np.array([0, 0, 0, 1]).reshape(1, 4)

    points3D = manager.points3D

    for k in imdata:
        im = imdata[k]
        w2c = im.cam_from_world.matrix()
        w2c = np.concatenate([w2c, bottom], axis=0)
        w2c_mats.append(w2c)

        # support different camera intrinsics
        camera_id = im.camera_id
        camera_ids.append(camera_id)

        # camera intrinsics
        cam = manager.cameras[camera_id]

        K = cam.calibration_matrix()
        K[:2, :] /= factor
        K_mats.append(K)
        Ks_dict[camera_id] = K

        # Get distortion parameters.
        type_ = cam.model
        if type_ == CameraModelId.SIMPLE_PINHOLE:
            params = np.empty(0, dtype=np.float32)
            camtype = "perspective"
        elif type_ == CameraModelId.PINHOLE:
            params = np.empty(0, dtype=np.float32)
            camtype = "perspective"
        if type_ == CameraModelId.SIMPLE_RADIAL:
            params = np.array([cam.params[4], 0.0, 0.0, 0.0], dtype=np.float32)
            camtype = "perspective"
        elif type_ == CameraModelId.RADIAL:
            params = np.array([cam.params[4], cam.params[5], 0.0, 0.0], dtype=np.float32)
            camtype = "perspective"
        elif type_ == CameraModelId.OPENCV:
            params = np.array(
                [cam.params[4], cam.params[5], cam.params[6], cam.params[7]],
                dtype=np.float32,
            )
            camtype = "perspective"
        elif type_ == CameraModelId.OPENCV_FISHEYE:
            params = np.array(
                [cam.params[4], cam.params[5], cam.params[6], cam.params[7]],
                dtype=np.float32,
            )
            camtype = "fisheye"
        assert (
            camtype == "perspective" or camtype == "fisheye"
        ), f"Only perspective and fisheye cameras are supported, got {type_}"
        params_dict[camera_id] = params
        imsize_dict[camera_id] = (cam.width // factor, cam.height // factor)
        mask_dict[camera_id] = None
        params_list.append(params)

        # Get scaled image dimensions
        width, height = imsize_dict[camera_id]
        sparse_depth_map = np.zeros((height, width), dtype=np.float32)

        # Iterate over all 2D points in the current image
        for point2D in im.points2D:
            point3D_id = point2D.point3D_id

            # Check if this 2D point has a corresponding 3D point
            # This is the corrected, more robust check:
            if point3D_id in points3D:
                # Get the 3D point object from the reconstruction
                point3D = points3D[point3D_id]

                # Get the 3D point's world coordinates
                xyz_world = point3D.xyz

                # Project 3D point into camera coordinates (using 4x4 w2c matrix)
                xyz_world_h = np.array([xyz_world[0], xyz_world[1], xyz_world[2], 1.0])
                xyz_cam = w2c @ xyz_world_h

                # Get the depth (Z-component in camera coordinates)
                depth = xyz_cam[2]

                # Only consider points in front of the camera
                if depth > 0:
                    # Get the 2D pixel coordinates and apply the scaling factor
                    u = int(round(point2D.xy[0] / factor))
                    v = int(round(point2D.xy[1] / factor))

                    # Check if the coordinates are within the scaled image bounds
                    if 0 <= u < width and 0 <= v < height:
                        # Check for existing depth. If multiple points project
                        # to the same pixel, keep the one with the smallest depth.
                        if sparse_depth_map[v, u] == 0 or sparse_depth_map[v, u] > depth:
                            sparse_depth_map[v, u] = depth
        # print(sparse_depth_map.shape)
        # print(sparse_depth_map.max(), sparse_depth_map.min(), np.count_nonzero(sparse_depth_map))
        # from osmsplat.misc.image_io import save_image, vis_depth_map
        # import torch
        # save_image(vis_depth_map(torch.from_numpy(sparse_depth_map)), f"./test_sparse_depth.png")

        save_name = Path(colmap_path).parent.parent / "sparse_depth_maps" / Path(f"{im.name}").stem
        if not save_name.parent.exists():
            save_name.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_name, sparse_depth_map)

        # sparse_depths_dict[im.name] = sparse_depth_map
    # print(f"[Parser] {len(imdata)} images, taken by {len(set(camera_ids))} cameras.")

    if len(imdata) == 0:
        raise ValueError("No images found in COLMAP.")
    if not (type_ == CameraModelId.PINHOLE or type_ == CameraModelId.SIMPLE_PINHOLE):
        # TODO add better warning
        # print("Warning: COLMAP Camera is not PINHOLE. Images have distortion.")
        pass
    w2c_mats = np.stack(w2c_mats, axis=0)

    # Convert extrinsics to camera-to-world.
    camtoworlds = np.linalg.inv(w2c_mats)

    # Image names from COLMAP. No need for permuting the poses according to
    # image names anymore.
    image_names = [imdata[k].name for k in imdata]

    # Previous Nerf results were generated with images sorted by filename,
    # ensure metrics are reported on the same test set.
    inds = np.argsort(image_names)
    image_names = [image_names[i] for i in inds]
    camtoworlds = camtoworlds[inds]
    # turn camtoworlds into list
    camtoworlds = [c2w for c2w in camtoworlds]
    camera_ids = [camera_ids[i] for i in inds]
    return image_names, camtoworlds, K_mats, params_list, type_


def read_colmap_data(colmap_path: Path, factor: int = 1):
    manager = Reconstruction(colmap_path)

    # Extract extrinsic matrices in world-to-camera format.
    imdata = manager.images
    w2c_mats = []
    camera_ids = []
    K_mats = []
    params_list = []
    Ks_dict = dict()
    params_dict = dict()
    imsize_dict = dict()  # width, height
    mask_dict = dict()
    bottom = np.array([0, 0, 0, 1]).reshape(1, 4)

    for k in imdata:
        im = imdata[k]
        w2c = im.cam_from_world.matrix()
        w2c = np.concatenate([w2c, bottom], axis=0)
        w2c_mats.append(w2c)

        # support different camera intrinsics
        camera_id = im.camera_id
        camera_ids.append(camera_id)

        # camera intrinsics
        cam = manager.cameras[camera_id]

        K = cam.calibration_matrix()
        K[:2, :] /= factor
        K_mats.append(K)
        Ks_dict[camera_id] = K

        # Get distortion parameters.
        type_ = cam.model
        if type_ == CameraModelId.SIMPLE_PINHOLE:
            params = np.empty(0, dtype=np.float32)
            camtype = "perspective"
        elif type_ == CameraModelId.PINHOLE:
            params = np.empty(0, dtype=np.float32)
            camtype = "perspective"
        if type_ == CameraModelId.SIMPLE_RADIAL:
            params = np.array([cam.params[4], 0.0, 0.0, 0.0], dtype=np.float32)
            camtype = "perspective"
        elif type_ == CameraModelId.RADIAL:
            params = np.array([cam.params[4], cam.params[5], 0.0, 0.0], dtype=np.float32)
            camtype = "perspective"
        elif type_ == CameraModelId.OPENCV:
            params = np.array(
                [cam.params[4], cam.params[5], cam.params[6], cam.params[7]],
                dtype=np.float32,
            )
            camtype = "perspective"
        elif type_ == CameraModelId.OPENCV_FISHEYE:
            params = np.array(
                [cam.params[4], cam.params[5], cam.params[6], cam.params[7]],
                dtype=np.float32,
            )
            camtype = "fisheye"
        assert (
            camtype == "perspective" or camtype == "fisheye"
        ), f"Only perspective and fisheye cameras are supported, got {type_}"
        params_dict[camera_id] = params
        imsize_dict[camera_id] = (cam.width // factor, cam.height // factor)
        mask_dict[camera_id] = None
        params_list.append(params)

    # print(f"[Parser] {len(imdata)} images, taken by {len(set(camera_ids))} cameras.")

    if len(imdata) == 0:
        raise ValueError("No images found in COLMAP.")
    if not (type_ == CameraModelId.PINHOLE or type_ == CameraModelId.SIMPLE_PINHOLE):
        # TODO add better warning
        # print("Warning: COLMAP Camera is not PINHOLE. Images have distortion.")
        pass
    w2c_mats = np.stack(w2c_mats, axis=0)

    # Convert extrinsics to camera-to-world.
    camtoworlds = np.linalg.inv(w2c_mats)

    # Image names from COLMAP. No need for permuting the poses according to
    # image names anymore.
    image_names = [imdata[k].name for k in imdata]

    # Previous Nerf results were generated with images sorted by filename,
    # ensure metrics are reported on the same test set.
    inds = np.argsort(image_names)
    image_names = [image_names[i] for i in inds]
    camtoworlds = camtoworlds[inds]
    # turn camtoworlds into list
    camtoworlds = [c2w for c2w in camtoworlds]
    camera_ids = [camera_ids[i] for i in inds]
    return image_names, camtoworlds, K_mats, params_list, type_


def undistort_images(intrinsics, rgb, mask):
    camera_type = intrinsics[0]

    width = int(intrinsics[1])
    height = int(intrinsics[2])
    fx = intrinsics[3]
    fy = intrinsics[4]
    cx = intrinsics[5]
    cy = intrinsics[6]
    distortion = np.array(intrinsics[7:])
    if distortion.shape == (1, 4):
        distortion = distortion[0]

    K = np.zeros([3, 3])
    K[0, 0] = fx
    K[0, 2] = cx
    K[1, 1] = fy
    K[1, 2] = cy
    K[2, 2] = 1

    K = colmap_to_opencv_intrinsics(K)
    if camera_type == "OPENCV_FISHEYE":
        assert len(distortion) == 4

        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K,
            distortion,
            (width, height),
            np.eye(3),
            balance=0.0,
        )
        # Make the cx and cy to be the center of the image
        new_K[0, 2] = width / 2.0
        new_K[1, 2] = height / 2.0

        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K, distortion, np.eye(3), new_K, (width, height), cv2.CV_32FC1
        )
    else:
        if len(distortion) <= 1 or sum(distortion) == 0:
            new_K = K
            return rgb, new_K
        else:
            new_K, _ = cv2.getOptimalNewCameraMatrix(
                K, distortion, (width, height), 1, (width, height), True
            )
            map1, map2 = cv2.initUndistortRectifyMap(
                K, distortion, np.eye(3), new_K, (width, height), cv2.CV_32FC1
            )

    undistorted_image = cv2.remap(
        rgb,
        map1,
        map2,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    # TODO: mask???
    # undistorted_mask = cv2.remap(mask, map1, map2, interpolation=cv2.INTER_LINEAR,
    #                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    new_K = opencv_to_colmap_intrinsics(new_K)
    return undistorted_image, new_K  # , undistorted_mask


def colmap_to_opencv_intrinsics(K):
    """
    Modify camera intrinsics to follow a different convention.
    Coordinates of the center of the top-left pixels are by default:
    - (0.5, 0.5) in Colmap
    - (0,0) in OpenCV
    """
    K = K.copy()
    K[0, 2] -= 0.5
    K[1, 2] -= 0.5
    return K


def opencv_to_colmap_intrinsics(K):
    """
    Modify camera intrinsics to follow a different convention.
    Coordinates of the center of the top-left pixels are by default:
    - (0.5, 0.5) in Colmap
    - (0,0) in OpenCV
    """
    K = K.copy()
    K[0, 2] += 0.5
    K[1, 2] += 0.5
    return K


if __name__ == "__main__":
    import os

    from tqdm import tqdm

    root = (
        Path(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets"))
        / "DL3DV-Benchmark"
        / "DL3DV-10K-Benchmark_localizable"
    )
    for scene_dir in tqdm(root.iterdir()):
        print(scene_dir)
        try:
            if not scene_dir.is_dir():
                continue
            colmap_path = scene_dir / "gaussian_splat" / "sparse" / "0"
            read_colmap_data_depth(colmap_path, factor=4)
        except Exception as e:
            print(f"Error processing {scene_dir}: {e}")
            continue
