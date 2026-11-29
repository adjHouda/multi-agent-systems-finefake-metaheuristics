"""
extract_features.py

Purpose:
    Extract numerical features from news text and images.

Models:
    1. SentenceTransformer: text feature extraction.
    2. CLIP: image feature extraction and text-image similarity.

Outputs:
    features.npz:
        text_features
        image_features
        clip_similarity
        has_image
        labels

    metadata.csv:
        Original text, labels, and image paths.

Checkpointing:
    Saves progress after every batch.
    Resumes interrupted extraction when run again with the same inputs.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image, UnidentifiedImageError
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

TEXT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

BATCH_SIZE = 32

TEXT_DIMENSION = 384
IMAGE_DIMENSION = 512

CHECKPOINT_VERSION = 1


# ---------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------

def save_progress(checkpoint_file, progress):

    temporary_file = checkpoint_file.with_suffix(".tmp")

    with open(temporary_file, "w") as file:
        json.dump(progress, file)

    temporary_file.replace(checkpoint_file)


def load_progress(checkpoint_file):

    if not checkpoint_file.exists():
        return None

    try:
        with open(checkpoint_file, "r") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return None


def create_memmap(path, shape, dtype):

    if not path.exists():
        array = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=dtype,
            shape=shape
        )

        array[:] = 0
        array.flush()

        return array

    return np.lib.format.open_memmap(
        path,
        mode="r+"
    )


# ---------------------------------------------------------
# Load the prepared dataset
# ---------------------------------------------------------

def load_dataset(csv_path):

    df = pd.read_csv(csv_path)

    required_columns = ["text", "label", "image_path"]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    df["text"] = df["text"].fillna("").astype(str)

    df = df[
        df["text"].str.strip() != ""
    ].reset_index(drop=True)

    df["label"] = df["label"].astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(
            "Labels must be 0 (real) or 1 (fake)."
        )

    df["image_path"] = (
        df["image_path"].fillna("").astype(str)
    )

    if len(df) == 0:
        raise ValueError("Dataset is empty.")

    return df


# ---------------------------------------------------------
# Extract text features with checkpoints
# ---------------------------------------------------------

def extract_text_features(
    texts,
    device,
    checkpoint_dir,
    progress
):

    number_samples = len(texts)

    checkpoint_path = checkpoint_dir / "text_features.npy"

    features = create_memmap(
        checkpoint_path,
        (number_samples, TEXT_DIMENSION),
        np.float32
    )

    start_index = progress["text_next"]

    if start_index >= number_samples:

        print("\nText extraction already completed.")

        return features

    print("\nLoading SentenceTransformer...")

    model = SentenceTransformer(
        TEXT_MODEL_NAME,
        device=device
    )

    print("Extracting text features...")

    for start in range(start_index, number_samples, BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            number_samples
        )

        batch_texts = texts[start:end]

        batch_features = model.encode(
            batch_texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        features[start:end] = batch_features.astype(
            np.float32
        )

        features.flush()

        progress["text_next"] = end

        save_progress(
            checkpoint_dir / "progress.json",
            progress
        )

        print(
            f"Text features: {end}/{number_samples}"
        )

    return features


# ---------------------------------------------------------
# Get CLIP embeddings
# ---------------------------------------------------------

def get_embeddings(output, attribute):

    if isinstance(output, torch.Tensor):
        return output

    if hasattr(output, attribute):
        return getattr(output, attribute)

    if hasattr(output, "pooler_output"):
        return output.pooler_output

    raise ValueError(
        f"Could not retrieve CLIP {attribute}."
    )


# ---------------------------------------------------------
# Extract image features with checkpoints
# ---------------------------------------------------------

def extract_image_features(
    df,
    device,
    image_root,
    checkpoint_dir,
    progress,
    text_only=False
):

    number_samples = len(df)

    image_features = create_memmap(
        checkpoint_dir / "image_features.npy",
        (number_samples, IMAGE_DIMENSION),
        np.float32
    )

    clip_similarity = create_memmap(
        checkpoint_dir / "clip_similarity.npy",
        (number_samples,),
        np.float32
    )

    has_image = create_memmap(
        checkpoint_dir / "has_image.npy",
        (number_samples,),
        np.bool_
    )

    if text_only:

        print("\nText-only mode: skipping image extraction.")

        return image_features, clip_similarity, has_image

    start_index = progress["image_next"]

    if start_index >= number_samples:

        print("\nImage extraction already completed.")

        return image_features, clip_similarity, has_image

    print("\nLoading CLIP...")

    model = CLIPModel.from_pretrained(
        CLIP_MODEL_NAME
    )

    processor = CLIPProcessor.from_pretrained(
        CLIP_MODEL_NAME
    )

    model = model.to(device)
    model.eval()

    texts = df["text"].tolist()
    image_paths = df["image_path"].tolist()

    for start in range(start_index, number_samples, BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            number_samples
        )

        batch_images = []
        batch_texts = []
        batch_indices = []

        try:

            # Load available images

            for index in range(start, end):

                path = image_paths[index]

                if not path.strip():
                    continue

                image_path = Path(path)

                if not image_path.is_absolute():

                    image_path = image_root / image_path

                if not image_path.is_file():
                    print(
                        f"Warning: Image not found: {image_path}"
                    )
                    continue

                try:

                    with Image.open(image_path) as image:

                        rgb_image = image.convert("RGB")

                    batch_images.append(rgb_image)

                    batch_texts.append(texts[index])

                    batch_indices.append(index)

                except (
                    OSError,
                    UnidentifiedImageError
                ):

                    print(
                        f"Warning: Could not read image: {image_path}"
                    )

            # Process images if available

            if batch_images:

                inputs = processor(
                    images=batch_images,
                    return_tensors="pt"
                )

                inputs = {
                    key: value.to(device)
                    for key, value in inputs.items()
                }

                text_inputs = processor(
                    text=batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt"
                )

                text_inputs = {
                    key: value.to(device)
                    for key, value in text_inputs.items()
                }

                with torch.inference_mode():

                    image_output = model.get_image_features(
                        **inputs
                    )

                    image_embeddings = get_embeddings(
                        image_output,
                        "image_embeds"
                    )

                    text_output = model.get_text_features(
                        **text_inputs
                    )

                    text_embeddings = get_embeddings(
                        text_output,
                        "text_embeds"
                    )

                    image_embeddings = (
                        torch.nn.functional.normalize(
                            image_embeddings,
                            p=2,
                            dim=1
                        )
                    )

                    text_embeddings = (
                        torch.nn.functional.normalize(
                            text_embeddings,
                            p=2,
                            dim=1
                        )
                    )

                    similarities = torch.sum(
                        image_embeddings * text_embeddings,
                        dim=1
                    )

                image_embeddings = (
                    image_embeddings.cpu().numpy()
                )

                similarities = similarities.cpu().numpy()

                for position, original_index in enumerate(
                    batch_indices
                ):

                    image_features[original_index] = (
                        image_embeddings[position]
                    )

                    clip_similarity[original_index] = (
                        similarities[position]
                    )

                    has_image[original_index] = True

        finally:

            for image in batch_images:
                image.close()

        # Save progress after each batch

        image_features.flush()
        clip_similarity.flush()
        has_image.flush()

        progress["image_next"] = end

        save_progress(
            checkpoint_dir / "progress.json",
            progress
        )

        print(
            f"Image features: {end}/{number_samples}"
        )

    print(
        "\nImages successfully processed:",
        int(has_image.sum())
    )

    return image_features, clip_similarity, has_image


# ---------------------------------------------------------
# Validate extracted features
# ---------------------------------------------------------

def validate_features(
    text_features,
    image_features,
    clip_similarity,
    labels
):

    number_samples = len(labels)

    expected_shapes = {
        "text_features": (
            number_samples,
            TEXT_DIMENSION
        ),
        "image_features": (
            number_samples,
            IMAGE_DIMENSION
        ),
        "clip_similarity": (number_samples,)
    }

    arrays = {
        "text_features": text_features,
        "image_features": image_features,
        "clip_similarity": clip_similarity
    }

    for name, expected_shape in expected_shapes.items():

        if arrays[name].shape != expected_shape:

            raise ValueError(
                f"Invalid shape for {name}: "
                f"{arrays[name].shape}"
            )

        if not np.isfinite(arrays[name]).all():

            raise ValueError(
                f"Non-finite values found in {name}."
            )

    if len(labels) != number_samples:
        raise ValueError("Invalid label count.")

    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Invalid labels.")

    print("\nFeature validation passed.")


# ---------------------------------------------------------
# Main feature extraction pipeline
# ---------------------------------------------------------

def extract_features(
    csv_path,
    output_dir,
    image_root=None,
    text_only=False
):

    csv_path = Path(csv_path)

    if image_root is None:
        image_root = csv_path.parent
    else:
        image_root = Path(image_root)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = output_dir / ".checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Using device:", device)
    print("CSV:", csv_path)
    print("Image root:", image_root)
    print("Output directory:", output_dir)

    df = load_dataset(csv_path)

    number_samples = len(df)

    print("Number of samples:", number_samples)

    # Identify the dataset and extraction configuration

    csv_hash = hashlib.sha256(
        csv_path.read_bytes()
    ).hexdigest()

    configuration = {
        "version": CHECKPOINT_VERSION,
        "csv_hash": csv_hash,
        "number_samples": number_samples,
        "text_model": TEXT_MODEL_NAME,
        "clip_model": CLIP_MODEL_NAME,
        "batch_size": BATCH_SIZE,
        "text_only": text_only
    }

    progress_file = checkpoint_dir / "progress.json"

    progress = load_progress(progress_file)

    if progress is None or progress.get("configuration") != configuration:

        print("\nStarting a new extraction.")

        progress = {
            "configuration": configuration,
            "text_next": 0,
            "image_next": 0
        }

        save_progress(
            progress_file,
            progress
        )

        # Remove old checkpoint arrays

        for name in [
            "text_features.npy",
            "image_features.npy",
            "clip_similarity.npy",
            "has_image.npy"
        ]:

            path = checkpoint_dir / name

            if path.exists():
                path.unlink()

    else:

        print("\nExisting checkpoints found.")
        print("Resuming extraction...")

    # Text extraction

    text_features = extract_text_features(
        df["text"].tolist(),
        device,
        checkpoint_dir,
        progress
    )

    # Image extraction

    image_features, clip_similarity, has_image = (
        extract_image_features(
            df,
            device,
            image_root,
            checkpoint_dir,
            progress,
            text_only
        )
    )

    labels = df["label"].to_numpy(
        dtype=np.int64
    )

    # Validate

    validate_features(
        text_features,
        image_features,
        clip_similarity,
        labels
    )

    # Save final output

    output_file = output_dir / "features.npz"

    np.savez_compressed(
        output_file,
        text_features=np.asarray(text_features),
        image_features=np.asarray(image_features),
        clip_similarity=np.asarray(clip_similarity),
        has_image=np.asarray(has_image),
        labels=labels
    )

    metadata_file = output_dir / "metadata.csv"

    df.to_csv(
        metadata_file,
        index=False
    )

    print("\nFeature extraction completed.")

    print("Text feature shape:", text_features.shape)
    print("Image feature shape:", image_features.shape)
    print("CLIP similarity shape:", clip_similarity.shape)

    print("Fake samples:", int((labels == 1).sum()))
    print("Real samples:", int((labels == 0).sum()))

    print("Samples with images:", int(has_image.sum()))
    print("Samples without images:", int((~has_image).sum()))

    print("Saved features:", output_file)
    print("Saved metadata:", metadata_file)


# ---------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Extract text and image features."
    )

    parser.add_argument(
        "--csv",
        required=True,
        help="Path to the prepared CSV dataset."
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Directory where features will be saved."
    )

    parser.add_argument(
        "--image-root",
        default=None,
        help="Root directory used to resolve relative image paths."
    )

    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Skip image feature extraction."
    )

    args = parser.parse_args()

    extract_features(
        args.csv,
        args.out,
        args.image_root,
        args.text_only
    )


if __name__ == "__main__":
    main()