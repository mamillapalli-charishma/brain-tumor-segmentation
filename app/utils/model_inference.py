from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import nibabel as nib

from scipy.ndimage import zoom
from monai.networks.nets import UNet


MRI_MODALITIES = ["flair", "t1", "t1ce", "t2"]
IMAGE_SIZE = (64, 64, 41)
FINAL_SIZE = (64, 64, 64)

PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_DIR / "models" / "brain_mask_constrained_unet.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_mri(volume):
    volume = volume.astype(np.float32)
    mask = volume > 0

    if not np.any(mask):
        return volume

    mean = volume[mask].mean()
    std = volume[mask].std()

    if std < 1e-8:
        return np.zeros_like(volume, dtype=np.float32)

    normalized = np.zeros_like(volume, dtype=np.float32)
    normalized[mask] = (volume[mask] - mean) / std

    return normalized


def resize_volume(volume, target_shape, order):
    factors = [
        target_shape[i] / volume.shape[i]
        for i in range(3)
    ]

    resized = zoom(
        volume,
        factors,
        order=order,
        mode="nearest"
    )

    output = np.zeros(target_shape, dtype=resized.dtype)

    common = tuple(
        slice(0, min(resized.shape[i], target_shape[i]))
        for i in range(3)
    )

    output[common] = resized[common]
    return output


def pad_volume(volume, final_shape):
    output = np.zeros(final_shape, dtype=volume.dtype)

    starts = [
        (final_shape[i] - volume.shape[i]) // 2
        for i in range(3)
    ]

    slices = tuple(
        slice(starts[i], starts[i] + volume.shape[i])
        for i in range(3)
    )

    output[slices] = volume
    return output


def preprocess_uploaded_files(uploaded_files):
    image_channels = []

    for modality in MRI_MODALITIES:
        if modality not in uploaded_files:
            raise ValueError(f"Missing MRI modality: {modality}")

        image = nib.load(uploaded_files[modality])
        volume = np.asarray(image.dataobj, dtype=np.float32)

        volume = normalize_mri(volume)
        volume = resize_volume(volume, IMAGE_SIZE, order=1)
        volume = pad_volume(volume, FINAL_SIZE)

        image_channels.append(volume)

    return np.stack(image_channels, axis=0).astype(np.float32)


def constrain_predictions(logits, inputs):
    brain_mask = torch.any(
        torch.abs(inputs) > 1e-6,
        dim=1,
        keepdim=True
    )

    constrained_logits = logits.clone()

    constrained_logits[:, 0] = torch.where(
        brain_mask[:, 0],
        logits[:, 0],
        torch.tensor(20.0, device=logits.device)
    )

    constrained_logits[:, 1:] = torch.where(
        brain_mask,
        logits[:, 1:],
        torch.full_like(logits[:, 1:], -20.0)
    )

    return constrained_logits


def load_model():
    model = UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        channels=(8, 16, 32, 64),
        strides=(2, 2, 2),
        num_res_units=1,
        dropout=0.1
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()

    return model


def predict(model, image_array):
    inputs = torch.from_numpy(image_array).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(inputs)
        logits = constrain_predictions(logits, inputs)
        probabilities = torch.softmax(logits, dim=1)
        prediction = torch.argmax(probabilities, dim=1)

    return (
        prediction[0].cpu().numpy().astype(np.uint8),
        probabilities[0].cpu().numpy()
    )
