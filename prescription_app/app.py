import streamlit as st
from PIL import Image
from pipeline import run_pipeline
from specialization_pipeline import detect_specialization_from_image

st.set_page_config(layout="wide")

st.title("💊 Prescription Medicine Detection")

st.write("Upload a prescription image to analyze the prescription.")

# -----------------------------
# Mode Selection
# -----------------------------
mode = st.radio(
    "Select Analysis Mode",
    ["Medicine Prediction", "Specialization Detection"]
)

uploaded_file = st.file_uploader(
    "Upload Prescription Image",
    type=["jpg","jpeg","png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Prescription", width=400)

    # ------------------------------------------------
    # MEDICINE DETECTION MODE
    # ------------------------------------------------
    if mode == "Medicine Prediction":

        with st.spinner("Running Detection Pipeline..."):

            output_image, df_probs, final_df, results_df, doctor_specialization = run_pipeline(
                image,
                uploaded_file.name
            )

        st.success("Processing Complete")

        st.subheader(f"Detected Doctor Specialization: {doctor_specialization}")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Detected Regions")
            st.image(output_image)

        with col2:
            st.subheader("Letter Probabilities")
            st.dataframe(df_probs)

        st.subheader("Medicine Predictions")
        st.dataframe(final_df)

        st.subheader("Ground Truth Matching")
        st.dataframe(results_df)

    # ------------------------------------------------
    # SPECIALIZATION DETECTION MODE
    # ------------------------------------------------
    if mode == "Specialization Detection":

        with st.spinner("Detecting Doctor Specialization..."):

            result = detect_specialization_from_image(
                image,
                uploaded_file.name
            )

        st.success("Specialization Detection Complete")

        st.subheader("Predicted Specialization")
        st.success(", ".join(result["predicted"]))

        if result["true"]:

            st.write("Actual Specialization:", ", ".join(result["true"]))

            st.write(f"Match Percentage: {result['percentage']:.1f}%")

            st.progress(result["percentage"] / 100)

        with st.expander("Show Extracted OCR Text"):
            st.text(result.get("ocr_text", "No OCR text extracted"))

        if result["correct"]:
            st.success("Prediction Correct ✅")
        else:
            st.error("Prediction Incorrect ❌")