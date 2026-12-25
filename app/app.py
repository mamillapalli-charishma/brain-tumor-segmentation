
import sys
import tempfile
from pathlib import Path
from datetime import datetime

import streamlit as st
import numpy as np
import nibabel as nib
import plotly.graph_objects as go
import pymongo
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "app"))

from utils.model_inference import load_model, predict, preprocess_uploaded_files
from utils.explainability import (
    mc_dropout_uncertainty,
    generate_gradcam
)


st.set_page_config(
    page_title="PerfSense",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Brain Tumor Segmentation")
st.caption("Robust and Explainable Brain Tumor Segmentation Using Uncertainty-Aware Deep Learning")

st.info(
    "Research prototype for brain MRI segmentation. "
    "This application is not intended for clinical diagnosis."
)

CLASS_NAMES = {
    0: "Background",
    1: "Necrotic / Non-enhancing tumour core",
    2: "Oedema",
    3: "Enhancing tumour"
}

@st.cache_resource
def get_model():
    return load_model()

@st.cache_resource
def get_database():
    client = pymongo.MongoClient(
        "mongodb://localhost:27017/",
        serverSelectionTimeoutMS=3000
    )
    client.admin.command("ping")
    return client["brain_tumor_segmentation"]["predictions"]


st.sidebar.header("Project information")
st.sidebar.write("Model: 3D MONAI U-Net")
st.sidebar.write("Input: 4 MRI modalities")
st.sidebar.write("Input size: 64 × 64 × 64")
st.sidebar.write("Device: CPU")

st.header("1. Patient information")

patient_id = st.text_input(
    "Patient ID",
    value="PATIENT_001"
)

st.header("2. Upload MRI scans")

st.write("Upload all four NIfTI files belonging to the same patient.")

uploaded_files = {}

for modality in ["flair", "t1", "t1ce", "t2"]:
    uploaded_files[modality] = st.file_uploader(
        f"Upload {modality.upper()} (.nii or .nii.gz)",
        type=["nii", "gz"],
        key=f"upload_{modality}"
    )

if st.button("Run Brain Tumor Segmentation", type="primary"):
    if not patient_id.strip():
        st.error("Please enter a patient ID.")
        st.stop()

    missing = [
        name.upper()
        for name, file in uploaded_files.items()
        if file is None
    ]

    if missing:
        st.error("Missing MRI files: " + ", ".join(missing))
        st.stop()

    try:
        with st.spinner("Loading MRI scans and preprocessing..."):
            with tempfile.TemporaryDirectory() as temp_dir:
                file_paths = {}

                for modality, uploaded in uploaded_files.items():
                    suffix = ".nii.gz" if uploaded.name.endswith(".nii.gz") else ".nii"
                    path = Path(temp_dir) / f"{modality}{suffix}"
                    path.write_bytes(uploaded.getvalue())
                    file_paths[modality] = str(path)

                image_array = preprocess_uploaded_files(file_paths)

                st.write("Preprocessed input:", image_array.shape)

                with st.spinner("Running trained U-Net model..."):
                    model = get_model()
                    prediction, probabilities = predict(
                        model,
                        image_array
                    )

                    with st.spinner("Calculating MC Dropout uncertainty (20 passes)..."):
                        uncertainty = mc_dropout_uncertainty(
                            model, image_array, passes=20
                        )

                    with st.spinner("Generating Grad-CAM explanation..."):
                        gradcam = generate_gradcam(
                            model, image_array, class_id=3
                        )

                # Predictive entropy from the model's output probabilities.
                entropy = uncertainty["predictive_entropy"]
                expected_entropy = uncertainty["expected_entropy"]
                mutual_information = uncertainty["mutual_information"]

                st.subheader("MC Dropout uncertainty results")

                metric1, metric2, metric3 = st.columns(3)

                metric1.metric(
                    "Predictive entropy",
                    f"{float(entropy.mean()):.5f}"
                )

                metric2.metric(
                    "Expected entropy",
                    f"{float(expected_entropy.mean()):.5f}"
                )

                metric3.metric(
                    "Mutual information",
                    f"{float(mutual_information.mean()):.5f}"
                )

                slice_index = prediction.shape[2] // 2

                st.success("Segmentation completed successfully!")

                st.header("3. Segmentation results")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted tumour voxels",
                        f"{int(np.sum(prediction > 0)):,}"
                    )

                with col2:
                    st.metric(
                        "Maximum predictive entropy",
                        f"{float(entropy.max()):.4f}"
                    )

                st.subheader("Predicted region distribution")

                for class_id in range(1, 4):
                    count = int(np.sum(prediction == class_id))
                    st.write(f"**{CLASS_NAMES[class_id]}:** {count:,} voxels")

                st.subheader("4. MRI and segmentation visualization")

                selected_slice = st.slider(
                    "Select axial slice",
                    min_value=0,
                    max_value=prediction.shape[2] - 1,
                    value=slice_index
                )

                flair_slice = image_array[0, :, :, selected_slice]
                mask_slice = prediction[:, :, selected_slice]
                entropy_slice = entropy[:, :, selected_slice]

                fig = go.Figure()

                fig.add_trace(go.Heatmap(
                    z=flair_slice.T,
                    colorscale="Gray",
                    showscale=False,
                    name="FLAIR"
                ))

                fig.add_trace(go.Heatmap(
                    z=np.where(mask_slice.T > 0, mask_slice.T, np.nan),
                    colorscale=[
                        [0.0, "blue"],
                        [0.34, "blue"],
                        [0.35, "yellow"],
                        [0.67, "yellow"],
                        [0.68, "red"],
                        [1.0, "red"]
                    ],
                    opacity=0.55,
                    showscale=True,
                    name="Segmentation",
                    colorbar=dict(
                        title="Class",
                        tickvals=[1, 2, 3],
                        ticktext=["Core", "Oedema", "Enhancing"]
                    )
                ))

                fig.update_layout(
                    title=f"FLAIR with segmentation overlay – Slice {selected_slice}",
                    height=550,
                    xaxis_title="X",
                    yaxis_title="Y"
                )

                st.plotly_chart(fig, use_container_width=True)

                entropy_fig = go.Figure(go.Heatmap(
                    z=entropy_slice.T,
                    colorscale="Viridis",
                    colorbar=dict(title="Entropy")
                ))

                entropy_fig.update_layout(
                    title="Predictive entropy map",
                    height=400
                )

                st.plotly_chart(
                    entropy_fig,
                    use_container_width=True
                )

                st.caption(
                    "MC Dropout uncertainty is estimated using 20 stochastic "
                    "forward passes. These values are research estimates, "
                    "not calibrated clinical confidence scores."
                )

                st.subheader("Grad-CAM explainability – Class 3")

                gradcam_slice = gradcam[:, :, selected_slice]

                gradcam_fig = go.Figure(
                    go.Heatmap(
                        z=gradcam_slice.T,
                        colorscale="Hot",
                        colorbar=dict(title="Activation")
                    )
                )

                gradcam_fig.update_layout(
                    title="Grad-CAM activation map",
                    height=400
                )

                st.plotly_chart(
                    gradcam_fig,
                    use_container_width=True
                )

                st.subheader("Mutual information map")

                mi_fig = go.Figure(
                    go.Heatmap(
                        z=mutual_information[:, :, selected_slice].T,
                        colorscale="Viridis",
                        colorbar=dict(title="Mutual information")
                    )
                )

                mi_fig.update_layout(
                    title="Epistemic uncertainty map",
                    height=400
                )

                st.plotly_chart(
                    mi_fig,
                    use_container_width=True
                )

                st.header("5. Download segmentation")

                nifti_image = nib.Nifti1Image(
                    prediction.astype(np.uint8),
                    affine=np.eye(4)
                )

                output_path = (
                    Path(temp_dir) / "brain_tumor_segmentation.nii.gz"
                )

                nib.save(nifti_image, str(output_path))

                segmentation_bytes = output_path.read_bytes()

                st.download_button(
                    label="Download segmentation (.nii.gz)",
                    data=segmentation_bytes,
                    file_name=f"{patient_id}_segmentation.nii.gz",
                    mime="application/gzip"
                )

                st.header("6. Save prediction to MongoDB")

                try:
                    collection = get_database()

                    record = {
                        "patient_id": patient_id.strip(),
                        "created_at": datetime.utcnow(),
                        "model": "brain_mask_constrained_unet",
                        "input_shape": list(image_array.shape),
                        "prediction_shape": list(prediction.shape),
                        "predicted_voxels": {
                            CLASS_NAMES[class_id]: int(
                                np.sum(prediction == class_id)
                            )
                            for class_id in range(1, 4)
                        },
                        "mean_predictive_entropy": float(entropy.mean()),
                        "max_predictive_entropy": float(entropy.max())
                    }

                    result = collection.insert_one(record)

                    st.success(
                        f"Prediction record saved. MongoDB ID: {result.inserted_id}"
                    )

                except Exception as db_error:
                    st.warning(
                        "Segmentation succeeded, but MongoDB saving failed: "
                        + str(db_error)
                    )

    except Exception as error:
        st.error(f"Application error: {error}")
        st.exception(error)


st.divider()

st.header("7. Previous prediction records")

if st.button("View MongoDB History"):
    try:
        collection = get_database()
        records = list(
            collection.find(
                {},
                {"_id": 0}
            ).sort("created_at", -1).limit(50)
        )

        if records:
            st.dataframe(records, use_container_width=True)
        else:
            st.info("No prediction records found.")

    except Exception as error:
        st.error(f"Could not retrieve MongoDB records: {error}")

st.divider()
st.caption("M.Tech AI/ML Research Project | Brain Tumor Segmentation")
