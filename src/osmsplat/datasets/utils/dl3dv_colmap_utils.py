import collections
import struct
from pathlib import Path
from typing import Dict

import numpy as np

CameraModel = collections.namedtuple("CameraModel", ["id", "model", "width", "height", "params"])
ImageRecord = collections.namedtuple(
    "ImageRecord", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"]
)


def read_cameras_binary(path_to_model_file: Path) -> Dict[int, CameraModel]:
    """Reads camera data from a COLMAP cameras.bin file."""
    cameras = {}
    with open(path_to_model_file, "rb") as fid:
        num_cameras = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_cameras):
            camera_properties = struct.unpack("<iiQQ", fid.read(24))
            camera_id, model_id, width, height = camera_properties

            # PINHOLE model has 4 parameters (fx, fy, cx, cy)
            num_params = 4
            params = struct.unpack("<" + "d" * num_params, fid.read(8 * num_params))

            cameras[camera_id] = CameraModel(
                id=camera_id, model="PINHOLE", width=width, height=height, params=np.array(params)
            )
    return cameras


def read_images_binary(path_to_model_file: Path) -> Dict[int, ImageRecord]:
    """Reads image data from a COLMAP images.bin file."""
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_reg_images):
            image_id = struct.unpack("<I", fid.read(4))[0]
            qvec = np.array(struct.unpack("<4d", fid.read(32)))
            tvec = np.array(struct.unpack("<3d", fid.read(24)))
            camera_id = struct.unpack("<I", fid.read(4))[0]

            image_name = ""
            char = fid.read(1)
            while char != b"\0":
                image_name += char.decode("ascii")
                char = fid.read(1)

            num_points2D = struct.unpack("<Q", fid.read(8))[0]
            xys = np.array(
                struct.unpack("<" + "dd" * num_points2D, fid.read(16 * num_points2D))
            ).reshape(num_points2D, 2)
            point3D_ids = np.array(
                struct.unpack("<" + "Q" * num_points2D, fid.read(8 * num_points2D))
            )

            images[image_id] = ImageRecord(
                id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=image_name,
                xys=xys,
                point3D_ids=point3D_ids,
            )
    return images


def read_images_poses_only_binary(path_to_model_file: Path) -> Dict[int, ImageRecord]:
    """Reads image data from a COLMAP images.bin file."""
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_reg_images):
            image_id = struct.unpack("<I", fid.read(4))[0]
            qvec = np.array(struct.unpack("<4d", fid.read(32)))
            tvec = np.array(struct.unpack("<3d", fid.read(24)))
            camera_id = struct.unpack("<I", fid.read(4))[0]

            image_name = ""
            char = fid.read(1)
            while char != b"\0":
                image_name += char.decode("ascii")
                char = fid.read(1)

            num_points2D = struct.unpack("<Q", fid.read(8))[0]
            bytes_to_skip = 16 * num_points2D
            fid.seek(bytes_to_skip, 1)
            bytes_to_skip = 8 * num_points2D
            fid.seek(bytes_to_skip, 1)

            images[image_id] = ImageRecord(
                id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=image_name,
                xys=None,
                point3D_ids=None,
            )
    return images
