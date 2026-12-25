
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.model_inference import DEVICE, constrain_predictions


TARGET_LAYER = (
    "model.1.submodule.1.submodule.1.submodule.conv.unit0.conv"
)


def mc_dropout_uncertainty(model, image_array, passes=20):
    """
    Estimate predictive entropy, expected entropy and
    mutual information using Monte Carlo Dropout.
    """

    inputs = torch.from_numpy(image_array).unsqueeze(0).to(DEVICE)

    model.eval()

    dropout_modules = [
        module for module in model.modules()
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))
    ]

    try:
        for module in dropout_modules:
            module.train()

        predictions = []

        with torch.no_grad():
            for _ in range(passes):
                logits = model(inputs)
                logits = constrain_predictions(logits, inputs)
                probabilities = torch.softmax(logits, dim=1)
                predictions.append(probabilities[0].cpu().numpy())

        predictions = np.stack(predictions, axis=0)

        mean_probabilities = predictions.mean(axis=0)

        predictive_entropy = -np.sum(
            mean_probabilities *
            np.log(mean_probabilities + 1e-8),
            axis=0
        )

        expected_entropy = -np.mean(
            np.sum(
                predictions * np.log(predictions + 1e-8),
                axis=1
            ),
            axis=0
        )

        mutual_information = np.maximum(
            predictive_entropy - expected_entropy,
            0
        )

        return {
            "mean_probabilities": mean_probabilities,
            "predictive_entropy": predictive_entropy.astype(np.float32),
            "expected_entropy": expected_entropy.astype(np.float32),
            "mutual_information": mutual_information.astype(np.float32),
            "passes": passes
        }

    finally:
        model.eval()


def generate_gradcam(model, image_array, class_id=3):
    """
    Generate 3D Grad-CAM for the selected tumour class.
    """

    inputs = torch.from_numpy(image_array).unsqueeze(0).to(DEVICE)
    inputs.requires_grad_(True)

    model.eval()

    activations = {}
    gradients = {}

    target_layer = model.get_submodule(TARGET_LAYER)

    def forward_hook(module, input, output):
        activations["value"] = output
        output.register_hook(
            lambda grad: gradients.update({"value": grad})
        )

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad(set_to_none=True)

        logits = model(inputs)
        constrained_logits = constrain_predictions(logits, inputs)

        score = constrained_logits[:, class_id].sum()
        score.backward()

        activation = activations["value"].detach()
        gradient = gradients["value"].detach()

        weights = gradient.mean(
            dim=(2, 3, 4),
            keepdim=True
        )

        cam = torch.relu(
            (weights * activation).sum(dim=1, keepdim=True)
        )

        cam = F.interpolate(
            cam,
            size=(64, 64, 64),
            mode="trilinear",
            align_corners=False
        )

        cam = cam[0, 0]

        cam = cam / (cam.max() + 1e-8)

        return cam.detach().cpu().numpy().astype(np.float32)

    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        model.eval()
