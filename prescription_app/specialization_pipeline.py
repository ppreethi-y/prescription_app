import cv2
import numpy as np
from PIL import Image
import pytesseract
import re
import pandas as pd
from fuzzywuzzy import fuzz


# -----------------------------
# Specialization Keywords
# -----------------------------

optimized_specs = {
    'General Physician': ['general medicine', 'general physician', 'md', 'gp'],
    'Cardiologist': ['cardiology', 'cardiologist', 'heart'],
    'Neurologist': ['neurology', 'neurologist', 'brain'],
    'Orthopedic': ['orthopedic', 'orthopaedic', 'bone', 'fracture'],
    'Dermatologist': ['dermatology', 'dermatologist', 'skin', 'dvl'],
    'Gynecologist': ['gynecology', 'gynecologist', 'obgyn', 'obstetrics'],
    'Pediatrician': ['pediatric', 'pediatrician', 'child specialist'],
    'ENT': ['ent', 'ear nose throat', 'otolaryngology'],
    'Ophthalmologist': ['ophthalmology', 'ophthalmologist', 'eye specialist'],
    'Diabetologist': ['diabetology', 'diabetologist', 'diabetes'],
    'Gastroenterologist': ['gastroenterology', 'gastroenterologist', 'liver'],
    'Psychiatrist': ['psychiatry', 'psychiatrist', 'mental health'],
    'Dentist': ['dentist', 'dental', 'tooth', 'teeth'],
    'General Surgeon': ['general surgery', 'laparoscopic', 'surgeon'],
}


# -----------------------------
# Label Normalization Mapping
# -----------------------------

label_mapping = {

    # Dentist
    "dental": "Dentist",
    "dentist": "Dentist",
    "dental surgeon": "Dentist",

    # Dermatologist
    "dvl": "Dermatologist",
    "skin": "Dermatologist",
    "skin specialist": "Dermatologist",
    "derma": "Dermatologist",
    "cosmetologist": "Dermatologist",
    "cosmetic dermatologist": "Dermatologist",
    "cosmetology": "Dermatologist",
    #ent
    "ent": "ENT",
    "ent specialist": "ENT",
    "ent surgeon": "ENT",
    "ear nose throat": "ENT",
    "otolaryngology": "ENT",
    # General Physician
    "general medicine": "General Physician",
    "general physician": "General Physician",
    "gp": "General Physician",
    "md": "General Physician",
    "physician": "General Physician",

    # Gynecologist
    "obg": "Gynecologist",
    "obgyn": "Gynecologist",
    "obstetrics": "Gynecologist",
    "gynaecologist": "Gynecologist",
    "gynecologist": "Gynecologist",
    "gynecology": "Gynecologist",

    # Orthopedic
    "orthopaedic": "Orthopedic",
    "orthopedic": "Orthopedic",
    "bone specialist": "Orthopedic",
    "ortho": "Orthopedic",

    # Pediatrician
    "pediatric": "Pediatrician",
    "paediatric": "Pediatrician",
    "child specialist": "Pediatrician",
    "child doctor": "Pediatrician",

    # ENT
    "ent specialist": "ENT",
    "ear nose throat": "ENT",
    "otolaryngology": "ENT",

    # Cardiologist
    "cardiology": "Cardiologist",
    "heart specialist": "Cardiologist",

    # Neurologist
    "neurology": "Neurologist",
    "brain specialist": "Neurologist",

    # Gastroenterologist
    "gastro": "Gastroenterologist",
    "gastroenterology": "Gastroenterologist",
    "liver specialist": "Gastroenterologist",

    # Diabetologist
    "diabetes": "Diabetologist",
    "diabetology": "Diabetologist",
    "diabetic specialist": "Diabetologist",

    # Psychiatrist
    "psychiatry": "Psychiatrist",
    "mental health": "Psychiatrist",
    "psych": "Psychiatrist",

    # General Surgeon
    "general surgery": "General Surgeon",
    "laparoscopic surgeon": "General Surgeon",
    "surgeon": "General Surgeon",
}


# -----------------------------
# Compile Regex Patterns
# -----------------------------

spec_patterns = {}

for spec, keywords in optimized_specs.items():

    patterns = []

    for kw in keywords:

        if len(kw) <= 3:
            patterns.append(r'(?<![a-zA-Z])' + re.escape(kw) + r'(?![a-zA-Z])')
        else:
            patterns.append(r'\b' + re.escape(kw) + r'\b')

    spec_patterns[spec] = re.compile('|'.join(patterns), re.IGNORECASE)


# -----------------------------
# Image Preprocessing
# -----------------------------

def preprocess_image(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (5,5), 0)

    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return thresh


# -----------------------------
# OCR Extraction
# -----------------------------

def extract_text_from_region(img):

    text = pytesseract.image_to_string(
        Image.fromarray(img),
        config="--oem 3 --psm 6 -l eng"
    )

    return text.lower()


# -----------------------------
# Specialization Detection
# -----------------------------

def detect_specialization_from_text(text):

    detected = []

    text_clean = " ".join(text.split())

    # Regex matching
    for spec, pattern in spec_patterns.items():

        if pattern.search(text_clean):
            detected.append(spec)

    # Fuzzy fallback
    if not detected:

        for spec, keywords in optimized_specs.items():

            for kw in keywords:

                threshold = 95 if len(kw) <= 3 else 90

                if fuzz.partial_ratio(kw, text_clean) >= threshold:
                    detected.append(spec)
                    break

    if not detected:
        detected = ["No specialization detected"]

    return list(set(detected))


# -----------------------------
# Crop Header + Footer
# -----------------------------

def crop_and_detect(img_bgr):

    h, w = img_bgr.shape[:2]

    dy = int(h * 0.4)

    regions = {
        "top": img_bgr[0:dy, 0:w],
        "bottom": img_bgr[h-dy:h, 0:w]
    }

    detected_specs = []
    ocr_texts = []

    for region in regions.values():

        processed = preprocess_image(region)

        text = extract_text_from_region(processed)

        ocr_texts.append(text)   # store OCR text

        specs = detect_specialization_from_text(text)

        detected_specs.extend(specs)

    detected_specs = list(set(detected_specs))

    if len(detected_specs) > 1 and "No specialization detected" in detected_specs:
        detected_specs.remove("No specialization detected")

    if not detected_specs:
        detected_specs = ["No specialization detected"]

    full_text = "\n".join(ocr_texts)

    return detected_specs, full_text


# -----------------------------
# Ground Truth Evaluation
# -----------------------------

def check_ground_truth(file_name, predicted_specs):

    try:

        df = pd.read_excel("data/input_labelled.xlsx")

        row = df[df["File Name"].str.lower() == file_name.lower()]

        if len(row) == 0:
            return None, False, 0

        true_spec_raw = str(row.iloc[0]["Specialization"])

        # handle multiple labels
        true_specs = [s.strip() for s in true_spec_raw.split(",")]

        # normalize ground truth
        true_specs = [
            label_mapping.get(s.lower(), s.title())
            for s in true_specs
        ]

        # normalize predictions
        normalized_preds = [
            label_mapping.get(p.lower(), p.title())
            for p in predicted_specs
        ]

        matches = len(set(true_specs) & set(normalized_preds))

        total_preds = len(normalized_preds)

        percentage = (matches / total_preds) * 100 if total_preds > 0 else 0

        correct = matches > 0

        return true_specs, correct, percentage

    except Exception as e:

        print("Ground truth check error:", e)

        return None, False, 0


# -----------------------------
# Main Function (Streamlit)
# -----------------------------

def detect_specialization_from_image(image, file_name):

    img_bgr = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )

    predicted_specs, ocr_text = crop_and_detect(img_bgr)

    true_spec, correct, percentage = check_ground_truth(
        file_name,
        predicted_specs
    )

    return {
        "predicted": predicted_specs,
        "true": true_spec,
        "correct": correct,
        "percentage": percentage,
        "ocr_text": ocr_text
    }