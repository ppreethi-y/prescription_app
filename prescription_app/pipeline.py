import cv2
import numpy as np
import pandas as pd
import re
from scipy.spatial.distance import pdist
from difflib import SequenceMatcher

SUPPORTED = {'A','B','C','E','F','G','I','L','M','O','P','R','S','T','W','Y','Z'}

def run_pipeline(uploaded_image, filename):

    img = np.array(uploaded_image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    orig = img.copy()

    image_filename = filename.strip().lower()

    # =========================================================
    # GET SPECIALIZATION FROM LABEL FILE
    # =========================================================

    label_df = pd.read_excel("data/input_labelled.xlsx")

    label_df["File Name"] = label_df["File Name"].str.strip().str.lower()

    row = label_df[label_df["File Name"] == image_filename]

    if not row.empty:
        doctor_specialization = row.iloc[0]["Specialization"]
    else:
        doctor_specialization = "unknown"

    # =========================================================
    # LOAD MEDICINE DATABASE
    # =========================================================

    med_df = pd.read_excel("data/classified_medicines_hybrid.xlsx")

    med_df["Assigned_Specialization"] = (
        med_df["Assigned_Specialization"]
        .str.lower()
        .str.replace("&","/")
        .str.replace(",","/")
    )

    alias_map = {
        "gynecologist":"gynaecologist",
        "gynaecologist":"gynaecologist",
        "laparoscopic":"gynaecologist",
        "laparoscopy":"gynaecologist",
    }

    def similar(a, b):
        return SequenceMatcher(None, a, b).ratio()


    def get_medicines_for_doctor_or(spec, df):

        raw_specs = re.split("[,/&]", spec.lower())

        normalized_specs = {
            s.strip(): alias_map.get(s.strip(), s.strip())
            for s in raw_specs if s.strip()
        }

        results = []

        for _, row in df.iterrows():

            assigned = row["Assigned_Specialization"].lower()

            for orig, mapped in normalized_specs.items():

                # direct match
                if mapped in assigned:
                    results.append({
                        "Medicine Name": row["Medicine Name"],
                        "Therapeutic Class": row["Therapeutic Class"]
                    })
                    break

                # fuzzy match (handles spelling differences)
                if similar(mapped, assigned) > 0.80:
                    results.append({
                        "Medicine Name": row["Medicine Name"],
                        "Therapeutic Class": row["Therapeutic Class"]
                    })
                    break

        
            return pd.DataFrame(results, columns=["Medicine Name","Therapeutic Class"])

    medicines = get_medicines_for_doctor_or(doctor_specialization, med_df)

    # fallback if nothing matched
    if medicines.empty:

        print("No specialization match. Using General Physician medicines.")

        medicines = med_df[
            med_df["Assigned_Specialization"]
            .str.lower()
            .str.contains("general physician")
        ][["Medicine Name","Therapeutic Class"]]
    # =========================================================
    # DETECT GREEN BOXES
    # =========================================================

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        np.array([35,80,80]),
        np.array([85,255,255])
    )

    cnts,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

    boxes = [(x,y,w,h) for c in cnts for (x,y,w,h) in [cv2.boundingRect(c)] if w>30 and h>20]

    boxes.sort(key=lambda b:(b[1],b[0]))

    # =========================================================
    # FEATURE FUNCTIONS
    # =========================================================

    def zone_strength(char):
        h = char.shape[0]
        return (
            np.sum(char[:h//3]),
            np.sum(char[h//3:2*h//3]),
            np.sum(char[2*h//3:])
        )

    def count_holes(char):

        char = (char>0).astype(np.uint8)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
        char = cv2.morphologyEx(char,cv2.MORPH_CLOSE,kernel,iterations=2)

        h,w = char.shape
        flood = char.copy()

        mask = np.zeros((h+2,w+2),np.uint8)

        cv2.floodFill(flood,mask,(0,0),2)

        holes = np.where((flood==0)&(char==0),1,0).astype(np.uint8)

        cnts,_ = cv2.findContours(holes,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

        hole_count = 0

        for c in cnts:

            area = cv2.contourArea(c)

            if area<20:
                continue

            if area>0.4*char.shape[0]*char.shape[1]:
                continue

            hole_count+=1

        return hole_count


    def count_endpoints(char):

        b = (char>0).astype(np.uint8)

        points=[]

        for y in range(1,b.shape[0]-1):
            for x in range(1,b.shape[1]-1):

                if b[y,x]==1:
                    if np.sum(b[y-1:y+2,x-1:x+2])-1==1:
                        points.append((x,y))

        if len(points)<=1:
            return len(points)

        d = pdist(points)

        return np.sum(d>10)

    # =========================================================
    # FIRST LETTER EXTRACTION
    # =========================================================

    def extract_first_letter(binary_word):

        num,_,stats,_ = cv2.connectedComponentsWithStats(binary_word,8)

        comps = [
            (x,y,w,h,a)
            for i,(x,y,w,h,a) in enumerate(stats)
            if i>0 and a>60 and h>10
        ]

        if not comps:
            return None

        comps.sort(key=lambda c:c[0])

        x,y,w,h,_ = comps[0]

        return binary_word[y:y+h,x:x+w]

    # =========================================================
    # LETTER SCORING
    # =========================================================

    def predict_letter_scores(char):

        scores = {l:1 for l in SUPPORTED}

        u,m,l = zone_strength(char)
        holes = count_holes(char)
        ends  = count_endpoints(char)
        aspect = char.shape[0] / max(char.shape[1],1)

        if holes == 2:
            scores['B'] += 4

        if holes == 1:
            scores['O'] += 3
            scores['P'] += 2
            scores['R'] += 2

        if ends >= 3:
            scores['R'] += 3

        if aspect > 2.5:
            scores['I'] += 3

        if m > u and m > l:
            scores['S'] += 2
            scores['C'] += 2
            scores['G'] += 2

        if holes >= 1 and aspect < 1.2:
            scores['R'] += 3

        scores = {k:max(v,0) for k,v in scores.items()}

        return scores

    # =========================================================
    # LETTER DETECTION
    # =========================================================

    gray = cv2.cvtColor(orig,cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray,(3,3),0)

    _,binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU
    )

    all_letter_probs=[]

    for i,(x,y,w,h) in enumerate(boxes,1):

        first_char = extract_first_letter(binary[y:y+h,x:x+w])

        if first_char is None:
            continue

        scores = predict_letter_scores(first_char)

        total = sum(scores.values())

        for letter,score in scores.items():

            all_letter_probs.append({
                "word_id":i,
                "predicted_letter":letter,
                "letter_probability_%":round(score/total*100,2)
            })

    df_probs = pd.DataFrame(all_letter_probs)

    # =========================================================
    # MEDICINE MATCHING
    # =========================================================

    medicines["first_letter"] = medicines["Medicine Name"].str[0].str.upper()

    rows=[]

    for _,p in df_probs.iterrows():

        wid = p["word_id"]
        letter = p["predicted_letter"]
        prob = p["letter_probability_%"]/100

        matches = medicines[
            medicines["first_letter"] == letter
        ]

        for _,m in matches.iterrows():

            rows.append({

                "word_id":wid,
                "predicted_letter":letter,
                "letter_probability_%":p["letter_probability_%"],
                "Medicine Name":m["Medicine Name"],
                "Therapeutic Class":m["Therapeutic Class"],
                "score":round(prob,3)

            })

    final_df = pd.DataFrame(
        rows,
        columns=[
            "word_id",
            "predicted_letter",
            "letter_probability_%",
            "Medicine Name",
            "Therapeutic Class",
            "score"
        ]
    ).drop_duplicates()
    # =========================================================
    # GROUND TRUTH CHECK
    # =========================================================

    gt_df = pd.read_excel("data/groundtruth_for_prescriptions.xlsx")

    gt_df["File Name"] = gt_df["File Name"].str.strip().str.lower()

    gt_rows = gt_df[gt_df["File Name"] == image_filename]

    gt_meds = []

    for meds in gt_rows["medicines"]:
        for m in meds.split(","):
            gt_meds.append(m.strip().lower())

    final_df["med_clean"] = final_df["Medicine Name"].str.lower().str.replace("-"," ")

    results=[]

    for true_med in gt_meds:

        first_word = true_med.split()[0]

        matches = final_df[
            final_df["med_clean"].str.contains(first_word)
        ]

        if not matches.empty:

            best = matches.iloc[0]

            results.append({
                "GroundTruth_Medicine":true_med,
                "Matched_Prediction":best["Medicine Name"],
                "Word_ID":best["word_id"],
                "Predicted_Letter":best["predicted_letter"],
                "Letter_Probability_%":best["letter_probability_%"],
                "Final_Score":best["score"]
            })

        else:

            results.append({
                "GroundTruth_Medicine":true_med,
                "Matched_Prediction":"NOT FOUND"
            })

    results_df = pd.DataFrame(results)

    return img, df_probs, final_df, results_df, doctor_specialization