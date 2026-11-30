import argparse
import os

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from osmsplat.misc.image_io import save_image, vis_depth_map

# --- UniK3D and Camera Model Imports ---
# Make sure you have installed the unik3d library: pip install unik3d
try:
    from unik3d.models import UniK3D
    from unik3d.utils.camera import (  # noqa: F401  (camera classes referenced by name)
        MEI,
        OPENCV,
        Fisheye624,
        Pinhole,
        Spherical,
    )
except ImportError:
    print("Error: The 'unik3d' library is not installed.")
    print(
        "Please install it following instructions at: https://github.com/lpiccinelli-eth/unik3d?tab=readme-ov-file"
    )
    exit(1)


# --- Helper function to save depth maps ---
def save_depth_map(path, depth_map, colormap=True):
    """
    Saves a depth map to a file.

    Args:
        path (str): The path to save the file to.
        depth_map (np.ndarray): The depth map to save.
        colormap (bool): If True, saves a colorized version for visualization.
                         Otherwise, saves the raw metric depth as a 16-bit PNG.
    """
    if colormap:
        # Normalize for visualization
        depth_map = torch.from_numpy(depth_map)
        depth_map[depth_map < 0] = -depth_map[depth_map < 0]
        save_image(vis_depth_map(depth_map), path)
    else:
        np.save(path, depth_map.astype(np.float16))


def process_vigor(root: str, save_dir: str, model, device):
    """
    Processes all images in the VIGOR dataset to generate and save depth maps.
    """
    cities = ("Chicago", "NewYork", "SanFrancisco", "Seattle")
    print("Processing VIGOR dataset...")

    for city in cities:
        pano_paths = os.path.join(root, city, "panorama")
        if not os.path.isdir(pano_paths):
            print(f"Warning: Panorama directory not found for {city}, skipping: {pano_paths}")
            continue

        pano_files = [
            os.path.join(pano_paths, f) for f in os.listdir(pano_paths) if f.endswith(".jpg")
        ]

        for image_path in tqdm(pano_files, desc=f"Processing {city} images"):
            base_name = os.path.splitext(os.path.basename(image_path))[0]

            output_path_raw = os.path.join(save_dir, "depth_maps", city, base_name + ".npy")
            output_path_vis = os.path.join(
                save_dir, "depth_maps_visualized", city, base_name + ".jpg"
            )

            if not os.path.exists(output_path_raw):
                os.makedirs(os.path.dirname(output_path_raw), exist_ok=True)
            if not os.path.exists(output_path_vis):
                os.makedirs(os.path.dirname(output_path_vis), exist_ok=True)

            # Load RGB image
            try:
                rgb_pil = Image.open(image_path).convert("RGB")
                rgb_tensor = torch.from_numpy(np.array(rgb_pil)).permute(2, 0, 1)  # C, H, W
            except Exception as e:
                print(f"Warning: Could not read image {image_path}. Skipping. Error: {e}")
                continue

            h, w = rgb_tensor.shape[1], rgb_tensor.shape[2]
            # VIGOR panoramas are spherical
            # params =  [fx, fy, cx, cy, W, H, HFoV/2, VFoV/2], fx,fy,cx,cy = dummy values
            params = (
                torch.from_numpy(np.array([1, 1, 1, 1, w, h, 180 * np.pi / 180, 90 * np.pi / 180]))
                .float()
                .to(device)
            )
            camera = Spherical(params)

            # Perform inference
            with torch.no_grad():
                predictions = model.infer(rgb_tensor, camera)

            # Get depth and convert to numpy array
            depth_tensor = predictions["depth"]  # predictions["points"]
            depth_numpy = depth_tensor.squeeze().cpu().numpy()

            # Save the raw and visualized depth maps
            save_depth_map(output_path_raw, depth_numpy, colormap=False)
            # save_depth_map(output_path_vis, depth_numpy, colormap=True)


def run_single_image(root: str, save_dir: str = "./scratch/", model=None, device=None):
    assert os.path.isfile(root), f"Provided path is not a file: {root}"
    try:
        rgb_pil = Image.open(root).convert("RGB")
        rgb_tensor = torch.from_numpy(np.array(rgb_pil)).permute(2, 0, 1)  # C, H, W
    except Exception as e:
        print(f"Warning: Could not read image {root}. Skipping. Error: {e}")
        return

    h, w = rgb_tensor.shape[1], rgb_tensor.shape[2]
    params = (
        torch.from_numpy(np.array([1, 1, 1, 1, w, h, 180 * np.pi / 180, 90 * np.pi / 180]))
        .float()
        .to(device)
    )
    camera = Spherical(params)

    # Perform inference
    with torch.no_grad():
        predictions = model.infer(rgb_tensor, camera)

    # Get depth and convert to numpy array
    points_tensor = predictions["points"].permute(0, 2, 3, 1).squeeze(0)
    print(points_tensor.shape)

    # two options, ray distance is  torch.norm(points_tensor, dim=-1) vs z distance torch.abs(points_tensor[..., -1])
    points_tensor = torch.norm(points_tensor, dim=-1)
    # points_tensor = torch.abs(points_tensor[..., -1]) # z component
    depth_numpy = points_tensor.cpu().numpy()

    # Save the raw and visualized depth maps
    save_depth_map(os.path.join(save_dir, "unik3d_depth_maps_raw"), depth_numpy, colormap=False)
    save_depth_map(
        os.path.join(save_dir, "unik3d_depth_maps_visualized.jpg"), depth_numpy, colormap=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Depth Estimation Script using UniK3D.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="vigor",
        help="Dataset to process ('vigor' or 'generic' or 'single' for single image).",
    )
    parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="Root directory of the dataset or the target directory for generic processing.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="lpiccinelli/unik3d-vitl",
        help="Name of the UniK3D model to use from Hugging Face Hub.",
    )
    args = parser.parse_args()

    # --- Setup Device and Model ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading UniK3D model: {args.model}...")
    model = UniK3D.from_pretrained(args.model)
    model = model.to(device)
    model.eval()

    if args.dataset.lower() == "vigor":
        process_vigor(
            root=args.root,
            save_dir=os.path.join(args.root, "depth_unik3d/"),
            model=model,
            device=device,
        )
    elif args.dataset.lower() == "single":
        run_single_image(
            root=args.root,
            model=model,
            device=device,
        )
    else:
        raise NotImplementedError(f"Dataset '{args.dataset}' is not implemented in this script.")
