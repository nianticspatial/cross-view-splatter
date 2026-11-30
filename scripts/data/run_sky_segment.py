import argparse
import copy
import os

import cv2
import numpy as np
import onnxruntime
import requests
from tqdm import tqdm


def get_sky_mask_model():
    onnx_model_path = os.path.join(
        os.environ.get("OSMSPLAT_WEIGHTS_ROOT", "./pretrained_weights"), "skyseg.onnx"
    )
    model_url = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"

    if not os.path.exists(onnx_model_path):
        print(f"'{onnx_model_path}' not found.")
        download_model(model_url, onnx_model_path)

    print("Initializing ONNX session...")
    skyseg_session = onnxruntime.InferenceSession(onnx_model_path)
    return skyseg_session


def download_model(url, save_path: str = "./pretrained_weights/skyseg.onnx"):
    """
    Downloads a file from a URL and saves it locally with a progress bar.
    """
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()  # Raise an exception for bad status codes
        total_size_in_bytes = int(response.headers.get("content-length", 0))
        block_size = 1024  # 1 Kibibyte

        with (
            open(save_path, "wb") as file,
            tqdm(
                desc=f"Downloading {os.path.basename(save_path)}",
                total=total_size_in_bytes,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024,
            ) as bar,
        ):
            for data in response.iter_content(block_size):
                bar.update(len(data))
                file.write(data)

        if total_size_in_bytes != 0 and bar.n != total_size_in_bytes:
            print("ERROR, something went wrong during download")
        else:
            print(f"Successfully downloaded {os.path.basename(save_path)}")

    except requests.exceptions.RequestException as e:
        print(f"Error downloading file: {e}")
        if os.path.exists(save_path):
            os.remove(save_path)  # Clean up partial file
        exit(1)


def run_skyseg(onnx_session, input_size, image):
    """
    Runs sky segmentation inference using the ONNX model.

    Args:
        onnx_session: The loaded ONNX runtime session.
        input_size: Target size for model input (width, height).
        image: Input image in BGR format (as read by OpenCV).

    Returns:
        np.ndarray: Grayscale segmentation mask.
    """
    # Pre-process: Resize, BGR->RGB, Transpose, PyTorch standardization, float32 cast
    temp_image = copy.deepcopy(image)
    resize_image = cv2.resize(temp_image, dsize=(input_size[1], input_size[0]))
    x = cv2.cvtColor(resize_image, cv2.COLOR_BGR2RGB)
    x = np.array(x, dtype=np.float32)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    x = (x / 255.0 - mean) / std
    x = x.transpose(2, 0, 1)
    x = x.reshape(-1, 3, input_size[0], input_size[1]).astype("float32")

    # Inference
    input_name = onnx_session.get_inputs()[0].name
    output_name = onnx_session.get_outputs()[0].name
    onnx_result = onnx_session.run([output_name], {input_name: x})

    # Post-process to create a clean grayscale mask
    onnx_result = np.array(onnx_result).squeeze()
    min_value = np.min(onnx_result)
    max_value = np.max(onnx_result)
    onnx_result = (onnx_result - min_value) / (max_value - min_value)
    onnx_result *= 255
    onnx_result = onnx_result.astype("uint8")

    return onnx_result


# --- Main Processing Function ---
def process_vigor(root: str, save_dir: str):
    """
    Processes all images in a directory to generate and save sky masks.
    """
    cities = ("Chicago", "NewYork", "SanFrancisco", "Seattle")

    onnx_model_path = os.path.join(
        os.environ.get("OSMSPLAT_WEIGHTS_ROOT", "./pretrained_weights"), "skyseg.onnx"
    )
    model_url = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"

    if not os.path.exists(onnx_model_path):
        print(f"'{onnx_model_path}' not found.")
        download_model(model_url, onnx_model_path)

    # Initialize ONNX session
    print("Initializing ONNX session...")
    skyseg_session = onnxruntime.InferenceSession(onnx_model_path)
    # The model expects a fixed input size
    model_input_shape = skyseg_session.get_inputs()[0].shape
    input_height, input_width = model_input_shape[2], model_input_shape[3]
    print(f"Model expects input size: {input_height}x{input_width}")

    for city in cities:
        pano_paths = os.path.join(root, city, "panorama")
        pano_files = [
            os.path.join(pano_paths, f) for f in os.listdir(pano_paths) if f.endswith(".jpg")
        ]
        for file in tqdm(pano_files, desc=f"Processing {city} images"):
            image_filepath = file
            # Read the image
            image = cv2.imread(image_filepath)
            if image is None:
                print(f"Warning: Could not read image {image_filepath}. Skipping.")

            original_height, original_width = image.shape[:2]

            # Generate new mask
            sky_mask_processed = run_skyseg(skyseg_session, (input_height, input_width), image)
            # Resize mask back to the original image dimensions
            sky_mask_resized = cv2.resize(sky_mask_processed, (original_width, original_height))

            mask_filepath = os.path.join(save_dir, city, os.path.basename(image_filepath))
            if not os.path.exists(os.path.dirname(mask_filepath)):
                os.makedirs(os.path.dirname(mask_filepath), exist_ok=True)
            # Save the mask
            cv2.imwrite(mask_filepath, sky_mask_resized)


def process_colmap(root, save_dir):
    skyseg_session = get_sky_mask_model()
    # The model expects a fixed input size
    model_input_shape = skyseg_session.get_inputs()[0].shape
    input_height, input_width = model_input_shape[2], model_input_shape[3]
    print(f"Model expects input size: {input_height}x{input_width}")

    print(f"Saving masks to: {save_dir}")
    image_dir = os.path.join(root, "images")
    if os.path.exists(image_dir):
        images = os.listdir(image_dir)
    else:
        image_dir = os.path.join(root, "images_4")
    images = os.listdir(image_dir)
    for file in tqdm(images, desc="Processing images"):
        image_filepath = os.path.join(image_dir, file)
        mask_filepath = os.path.join(save_dir, os.path.basename(image_filepath))

        if os.path.exists(mask_filepath):
            continue

        try:
            image = cv2.imread(image_filepath)
            if image is None:
                print(f"Warning: Could not read image {image_filepath}. Skipping.")

            original_height, original_width = image.shape[:2]

            # Generate new mask
            sky_mask_processed = run_skyseg(skyseg_session, (input_height, input_width), image)
            # Resize mask back to the original image dimensions
            sky_mask_resized = cv2.resize(sky_mask_processed, (original_width, original_height))

            if not os.path.exists(os.path.dirname(mask_filepath)):
                os.makedirs(os.path.dirname(mask_filepath), exist_ok=True)
            # Save the mask
            cv2.imwrite(mask_filepath, sky_mask_resized)
        except Exception as e:
            print(f"Error processing {image_filepath}: {e}")
            continue


def process_metropolis(root: str, save_dir: str):
    skyseg_session = get_sky_mask_model()
    # The model expects a fixed input size
    model_input_shape = skyseg_session.get_inputs()[0].shape
    input_height, input_width = model_input_shape[2], model_input_shape[3]
    print(f"Model expects input size: {input_height}x{input_width}")

    print(f"Saving masks to: {save_dir}")

    image_dirs = ["CAM_FRONT", "CAM_BACK", "CAM_LEFT", "CAM_RIGHT"]
    image_dirs = [os.path.join(root, "sample_data", d) for d in image_dirs]

    for dir in image_dirs:
        images = os.listdir(dir)
        for file in tqdm(images, desc=f"Processing images in {dir}"):
            image_filepath = os.path.join(dir, file)

            relative_path = os.path.relpath(image_filepath, root)
            mask_filepath = os.path.join(save_dir, relative_path)

            if os.path.exists(mask_filepath):
                print(f"Mask already exists for {image_filepath}, skipping.")
                continue

            try:
                image = cv2.imread(image_filepath)
                if image is None:
                    print(f"Warning: Could not read image {image_filepath}. Skipping.")

                original_height, original_width = image.shape[:2]

                # Generate new mask
                sky_mask_processed = run_skyseg(skyseg_session, (input_height, input_width), image)
                # Resize mask back to the original image dimensions
                sky_mask_resized = cv2.resize(sky_mask_processed, (original_width, original_height))

                if not os.path.exists(os.path.dirname(mask_filepath)):
                    os.makedirs(os.path.dirname(mask_filepath), exist_ok=True)
                # Save the mask
                cv2.imwrite(mask_filepath, sky_mask_resized)
            except Exception as e:
                print(f"Error processing {image_filepath}: {e}")
                continue


def process_tandt(root: str, save_dir: str):
    skyseg_session = get_sky_mask_model()
    # The model expects a fixed input size
    model_input_shape = skyseg_session.get_inputs()[0].shape
    input_height, input_width = model_input_shape[2], model_input_shape[3]
    print(f"Model expects input size: {input_height}x{input_width}")

    print(f"Saving masks to: {save_dir}")

    scenes = [
        "Horse",
        "Family",
        "Francis",
        "Lighthouse",
        "Barn",
        "Playground",
        "Courthouse",
        "Temple",
        "Ignatius",
        "Truck",
    ]
    for scene in scenes:
        dir = os.path.join(root, scene, "images")
        images = sorted(os.listdir(dir))
        for file in tqdm(images, desc=f"Processing images in {dir}"):
            image_filepath = os.path.join(dir, file)

            mask_filepath = os.path.join(
                save_dir, scene, os.path.basename(image_filepath).replace(".jpg", ".png")
            )

            if os.path.exists(mask_filepath):
                print(f"Mask already exists for {image_filepath}, skipping.")
                continue

            try:
                image = cv2.imread(image_filepath)
                if image is None:
                    print(f"Warning: Could not read image {image_filepath}. Skipping.")

                original_height, original_width = image.shape[:2]

                # Generate new mask
                sky_mask_processed = run_skyseg(skyseg_session, (input_height, input_width), image)
                # Resize mask back to the original image dimensions
                sky_mask_resized = cv2.resize(sky_mask_processed, (original_width, original_height))

                if not os.path.exists(os.path.dirname(mask_filepath)):
                    os.makedirs(os.path.dirname(mask_filepath), exist_ok=True)
                # Save the mask
                cv2.imwrite(mask_filepath, sky_mask_resized)
            except Exception as e:
                print(f"Error processing {image_filepath}: {e}")
                continue


# --- Script Entry Point ---
if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Sky Segmentation Script using ONNX.")
    parser.add_argument(
        "--dataset", type=str, default="vigor", help="Dataset to process. vigor, colmap, metropolis"
    )
    parser.add_argument(
        "--root",
        type=str,
        default=os.path.join(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets"), "VIGOR"),
        help="Root directory of the dataset.",
    )

    args = parser.parse_args()

    root = Path(args.root)
    if args.dataset == "vigor":
        process_vigor(root=root, save_dir=root / "sky_masks/")
    elif args.dataset == "colmap":
        process_colmap(root=root, save_dir=root / "sky_masks/")
    elif args.dataset == "metropolis":
        process_metropolis(root=root, save_dir=root / "sky_masks/")
    elif args.dataset == "tandt":
        process_tandt(root=root, save_dir=root / "sky_masks/")
    else:
        raise NotImplementedError(f"Dataset '{args.dataset}' is not implemented in this script.")
