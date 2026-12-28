
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "alzheimers_model.joblib"
FEATURES_PATH = BASE / "model_feature_columns.json"
SELECTED_PATH = BASE / "selected_model_genes.json"

st.set_page_config(
    page_title="Alzheimer's Research AI Prototype",
    page_icon="🧠",
    layout="wide"
)

st.title("Alzheimer's Transcriptomic AI Research Prototype")

st.write(
    "A research demonstration that analyses processed "
    "gene-expression profiles from brain-tissue samples."
)

st.warning(
    "Research use only. This application is not a medical "
    "diagnostic tool, does not predict an individual's future "
    "risk, and must not be used to make healthcare decisions."
)

required_files = [
    MODEL_PATH,
    FEATURES_PATH,
    SELECTED_PATH
]

if not all(path.exists() for path in required_files):
    st.error(
        "One or more model files are missing. "
        "Keep the application files together."
    )
    st.stop()

model = joblib.load(MODEL_PATH)

with open(FEATURES_PATH, "r") as file:
    feature_columns = json.load(file)

with open(SELECTED_PATH, "r") as file:
    selected_genes = json.load(file)

st.subheader("Model information")

st.write("Model features:", len(feature_columns))
st.write("Selected gene features:", len(selected_genes))

st.subheader("Upload expression data")

st.info(
    "Upload a CSV with one sample per row and gene symbols "
    "as column names. The uploaded data must use a compatible "
    "expression scale and preprocessing method."
)

uploaded = st.file_uploader(
    "Upload samples-by-genes CSV",
    type=["csv"]
)

if uploaded is not None:

    try:

        input_df = pd.read_csv(uploaded)

        input_df.columns = [
            str(c).strip().replace('"', "").replace("'", "")
            for c in input_df.columns
        ]

        sample_id_col = None

        possible_id_names = [
            "Sample_ID",
            "Sample",
            "GSM",
            "geo_accession",
            "sample_id"
        ]

        for col in input_df.columns:

            if col.lower() in [
                name.lower() for name in possible_id_names
            ]:
                sample_id_col = col
                break

        if sample_id_col is not None:

            sample_ids = input_df[sample_id_col].astype(str)

            expression_df = input_df.drop(
                columns=[sample_id_col]
            )

        else:

            sample_ids = pd.Series([
                f"Uploaded_Sample_{i + 1}"
                for i in range(len(input_df))
            ])

            expression_df = input_df.copy()

        expression_df = expression_df.apply(
            pd.to_numeric,
            errors="coerce"
        )

        expression_df = expression_df.loc[
            :, ~expression_df.columns.duplicated()
        ]

        overlap = [
            gene for gene in selected_genes
            if gene in expression_df.columns
        ]

        coverage = (
            len(overlap) / max(1, len(selected_genes))
        )

        st.write(
            "Selected-gene coverage:",
            f"{coverage * 100:.1f}%"
        )

        if coverage < 0.80:

            st.error(
                "At least 80% of the selected model genes "
                "must be present in the uploaded file."
            )

            st.stop()

        aligned = expression_df.reindex(
            columns=feature_columns
        )

        predictions = model.predict(aligned)

        probabilities = model.predict_proba(aligned)

        ad_class_index = list(
            model.classes_
        ).index(1)

        ad_probabilities = probabilities[
            :, ad_class_index
        ]

        results = pd.DataFrame({
            "Sample_ID": sample_ids.values,
            "Research_Model_Output": [
                "AD-like profile" if p == 1 else "Control-like profile"
                for p in predictions
            ],
            "AD_Model_Probability": ad_probabilities
        })

        st.subheader("Research model outputs")

        st.dataframe(
            results,
            use_container_width=True
        )

        st.download_button(
            "Download results CSV",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="research_model_outputs.csv",
            mime="text/csv"
        )

        st.caption(
            "Probabilities represent outputs of this trained "
            "research model, not a patient's clinical probability "
            "of having Alzheimer's disease."
        )

    except Exception as error:

        st.error(
            "The uploaded file could not be processed."
        )

        st.exception(error)
