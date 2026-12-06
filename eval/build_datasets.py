"""Build the benchmark datasets used by run_eval.py.

    docker compose run --rm api python /eval/build_datasets.py            # everything available
    docker compose run --rm api python /eval/build_datasets.py --only ocr

What it produces, and where the data comes from:

  retrieval, extraction,   SYNTHETIC. A seeded generator writes records for 12 fictional patients
  groundedness, ocr        (72 documents). Because the generator knows every fact it wrote, the
                           gold answers are exact. No real patient data is involved. Synthetic
                           records are cleaner than real ones, so treat these scores as an upper
                           bound and re-run on your own held-out data before clinical use.
  llm_qa                   PUBLIC. A fixed random sample of the MedQA-USMLE 4-option test split
                           (expects datasets/_raw/medqa_test.jsonl).
  imaging                  PUBLIC. NIH ChestX-ray14 images from the official *test* list, which is
                           patient-disjoint from the train/val list (expects the files named in
                           build_imaging below under datasets/_raw/).

After building, index the synthetic records with seed_corpus.py so the retrieval suite has
something to search.
"""

import argparse
import csv
import io
import json
import random
import zipfile
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "datasets"
RAW = DATA / "_raw"
SEED = 20261112

# --------------------------------------------------------------------------- clinical vocabulary
# name -> (doses, frequencies, drug class as a clinician would ask for it)
MEDS = {
    "Furosemide": (["20 mg", "40 mg", "80 mg"], ["daily", "twice daily"], "loop diuretic"),
    "Metoprolol succinate": (["25 mg", "50 mg", "100 mg"], ["daily"], "beta blocker"),
    "Sacubitril/valsartan": (["24/26 mg", "49/51 mg", "97/103 mg"], ["twice daily"], "ARNI"),
    "Apixaban": (["2.5 mg", "5 mg"], ["twice daily"], "anticoagulant (blood thinner)"),
    "Spironolactone": (["12.5 mg", "25 mg", "50 mg"], ["daily"], "mineralocorticoid receptor antagonist"),
    "Metformin": (["500 mg", "850 mg", "1000 mg"], ["twice daily"], "biguanide for diabetes"),
    "Empagliflozin": (["10 mg", "25 mg"], ["daily"], "SGLT2 inhibitor"),
    "Atorvastatin": (["20 mg", "40 mg", "80 mg"], ["nightly"], "statin"),
    "Lisinopril": (["5 mg", "10 mg", "20 mg", "40 mg"], ["daily"], "ACE inhibitor"),
    "Insulin glargine": (["12 units", "18 units", "24 units", "30 units"], ["at bedtime"], "long-acting insulin"),
    "Tiotropium": (["18 mcg"], ["inhaled daily"], "long-acting anticholinergic inhaler"),
    "Albuterol": (["90 mcg"], ["2 puffs every 4 hours as needed"], "rescue inhaler"),
    "Prednisone": (["5 mg", "10 mg", "40 mg"], ["daily"], "oral corticosteroid"),
    "Azithromycin": (["250 mg", "500 mg"], ["daily"], "macrolide antibiotic"),
    "Omeprazole": (["20 mg", "40 mg"], ["daily before breakfast"], "proton pump inhibitor"),
    "Ceftriaxone": (["1 g", "2 g"], ["IV every 24 hours"], "cephalosporin antibiotic"),
    "Doxycycline": (["100 mg"], ["twice daily"], "tetracycline antibiotic"),
    "Montelukast": (["10 mg"], ["nightly"], "leukotriene receptor antagonist"),
    "Ferrous sulfate": (["325 mg"], ["daily", "every other day"], "iron supplement"),
    "Aspirin": (["81 mg"], ["daily"], "antiplatelet"),
    "Clopidogrel": (["75 mg"], ["daily"], "P2Y12 inhibitor"),
    "Rosuvastatin": (["10 mg", "20 mg", "40 mg"], ["daily"], "statin"),
    "Amlodipine": (["2.5 mg", "5 mg", "10 mg"], ["daily"], "calcium channel blocker"),
    "Losartan": (["25 mg", "50 mg", "100 mg"], ["daily"], "angiotensin receptor blocker"),
    "Lactulose": (["20 g", "30 g"], ["three times daily"], "ammonia-lowering laxative"),
    "Rifaximin": (["550 mg"], ["twice daily"], "non-absorbed antibiotic"),
    "Propranolol": (["10 mg", "20 mg", "40 mg"], ["twice daily"], "non-selective beta blocker"),
    "Methotrexate": (["10 mg", "15 mg", "20 mg"], ["once weekly"], "disease-modifying antirheumatic drug"),
    "Folic acid": (["1 mg"], ["daily"], "vitamin supplement"),
    "Alendronate": (["70 mg"], ["once weekly"], "bisphosphonate"),
    "Hydroxychloroquine": (["200 mg", "400 mg"], ["daily"], "antimalarial DMARD"),
    "Levothyroxine": (["50 mcg", "75 mcg", "100 mcg", "125 mcg"], ["daily on an empty stomach"],
                      "thyroid hormone replacement"),
    "Sertraline": (["50 mg", "100 mg", "150 mg"], ["daily"], "SSRI antidepressant"),
    "Sumatriptan": (["50 mg", "100 mg"], ["as needed at migraine onset"], "triptan"),
    "Topiramate": (["25 mg", "50 mg"], ["twice daily"], "migraine preventive"),
    "Ticagrelor": (["90 mg"], ["twice daily"], "P2Y12 inhibitor"),
    "Nitroglycerin": (["0.4 mg"], ["sublingual as needed for chest pain"], "nitrate"),
    "Allopurinol": (["100 mg", "200 mg", "300 mg"], ["daily"], "urate-lowering drug"),
    "Colchicine": (["0.6 mg"], ["daily", "twice daily"], "anti-inflammatory for gout"),
    "Semaglutide": (["0.5 mg", "1 mg"], ["subcutaneous once weekly"], "GLP-1 receptor agonist"),
    "Warfarin": (["2.5 mg", "5 mg", "7.5 mg"], ["daily"], "vitamin K antagonist"),
    "Digoxin": (["0.125 mg", "0.25 mg"], ["daily"], "cardiac glycoside"),
    "Gabapentin": (["100 mg", "300 mg", "600 mg"], ["three times daily"], "neuropathic pain agent"),
    "Tamsulosin": (["0.4 mg"], ["nightly"], "alpha blocker"),
    "Donepezil": (["5 mg", "10 mg"], ["nightly"], "cholinesterase inhibitor"),
    "Carbidopa/levodopa": (["25/100 mg"], ["three times daily"], "dopamine replacement"),
}

# name -> (unit, low, high, decimals, reference text, how a clinician asks about it)
LABS = {
    "BNP": ("pg/mL", 450, 2400, 0, "< 100", "natriuretic peptide"),
    "Creatinine": ("mg/dL", 1.4, 2.9, 1, "0.7-1.3", "serum creatinine"),
    "Potassium": ("mmol/L", 5.1, 5.9, 1, "3.5-5.0", "potassium"),
    "Sodium": ("mmol/L", 126, 134, 0, "135-145", "sodium"),
    "HbA1c": ("%", 7.2, 10.8, 1, "< 5.7", "long-term glucose control"),
    "eGFR": ("mL/min/1.73m2", 28, 58, 0, "> 60", "kidney filtration rate"),
    "LDL cholesterol": ("mg/dL", 118, 196, 0, "< 100", "bad cholesterol"),
    "Urine albumin-creatinine ratio": ("mg/g", 45, 620, 0, "< 30", "protein in the urine"),
    "White blood cell count": ("x10^9/L", 12.1, 21.5, 1, "4.0-11.0", "leukocyte count"),
    "C-reactive protein": ("mg/L", 24, 188, 0, "< 5", "inflammatory marker"),
    "Procalcitonin": ("ng/mL", 0.6, 9.4, 1, "< 0.1", "bacterial infection marker"),
    "Hemoglobin": ("g/dL", 7.4, 10.9, 1, "12.0-16.0", "anemia check"),
    "Lactate": ("mmol/L", 2.3, 4.8, 1, "0.5-2.0", "lactic acid"),
    "INR": ("", 1.5, 3.9, 1, "0.9-1.1", "clotting time ratio"),
    "Platelet count": ("x10^9/L", 48, 128, 0, "150-400", "thrombocytes"),
    "Total bilirubin": ("mg/dL", 2.1, 7.8, 1, "0.2-1.2", "jaundice marker"),
    "Albumin": ("g/dL", 2.1, 3.2, 1, "3.5-5.0", "serum protein made by the liver"),
    "Erythrocyte sedimentation rate": ("mm/hr", 38, 96, 0, "< 20", "sed rate"),
    "ALT": ("U/L", 62, 240, 0, "7-56", "liver enzyme"),
    "25-hydroxyvitamin D": ("ng/mL", 9, 19, 0, "30-100", "vitamin D level"),
    "TSH": ("mIU/L", 6.8, 24.0, 1, "0.4-4.0", "thyroid stimulating hormone"),
    "Free T4": ("ng/dL", 0.4, 0.7, 1, "0.8-1.8", "free thyroxine"),
    "Ferritin": ("ng/mL", 6, 14, 0, "15-150", "iron stores"),
    "Troponin I": ("ng/mL", 0.9, 14.6, 1, "< 0.04", "cardiac injury marker"),
    "Uric acid": ("mg/dL", 8.2, 11.6, 1, "3.5-7.2", "urate level"),
    "Triglycerides": ("mg/dL", 210, 480, 0, "< 150", "blood fats"),
    "Fasting glucose": ("mg/dL", 142, 286, 0, "70-99", "fasting blood sugar"),
    "Magnesium": ("mg/dL", 1.1, 1.5, 1, "1.7-2.2", "magnesium"),
    "Vitamin B12": ("pg/mL", 110, 190, 0, "200-900", "cobalamin"),
    "PSA": ("ng/mL", 5.2, 14.8, 1, "< 4.0", "prostate antigen"),
}
LOW_LABS = {"Sodium", "eGFR", "Hemoglobin", "Platelet count", "Albumin", "25-hydroxyvitamin D", "Free T4",
            "Ferritin", "Magnesium", "Vitamin B12"}

ALLERGIES = ["Penicillin (rash)", "Sulfonamides (hives)", "Iodinated contrast (anaphylaxis)", "Codeine (nausea)",
             "Latex (contact dermatitis)", "Amoxicillin (angioedema)", "Morphine (itching)",
             "Shellfish (throat swelling)", "Ibuprofen (wheezing)", "Vancomycin (flushing)"]
SMOKING = ["Former smoker, quit 6 years ago after a 30 pack-year history", "Never smoker",
           "Current smoker, one pack per day for 22 years", "Former smoker, quit 14 months ago",
           "Smokes about 5 cigarettes per day and is contemplating quitting",
           "Never smoker with second-hand exposure at home"]
ALCOHOL = ["Drinks two glasses of wine per week", "No alcohol use", "Abstinent from alcohol for 3 years",
           "Drinks 3 to 4 beers on weekends", "Rare alcohol on social occasions"]
LIVING = ["Lives with spouse in a second-floor apartment", "Lives alone and receives meals on wheels",
          "Lives with adult daughter who manages medications", "Resident of an assisted living facility",
          "Lives with partner and works as a school bus driver", "Retired teacher living with a sibling"]
FAMILY = ["Father died of myocardial infarction at age 58", "Mother had breast cancer diagnosed at age 62",
          "Brother has type 1 diabetes", "Sister had a stroke at age 49", "Mother has rheumatoid arthritis",
          "Father had colon cancer at age 66", "No family history of early cardiovascular disease",
          "Maternal aunt had ovarian cancer", "Father and paternal uncle both had gout",
          "Mother had Hashimoto thyroiditis", "Brother died of cirrhosis at age 51",
          "Father had chronic obstructive pulmonary disease"]

# Twelve coherent clinical pictures. Every condition named anywhere in a patient's documents comes
# from `conditions`, so the extraction gold standard is complete.
PROFILES = [
    dict(key="hf", complaint="Shortness of breath and leg swelling for 4 days",
         conditions=["Heart failure with reduced ejection fraction", "Hypertension", "Atrial fibrillation"],
         meds=["Furosemide", "Metoprolol succinate", "Sacubitril/valsartan", "Apixaban", "Spironolactone"],
         labs=["BNP", "Creatinine", "Potassium", "Sodium"], labs2=["LDL cholesterol", "Magnesium", "TSH"],
         modality="Chest X-ray", findings="The cardiac silhouette is enlarged. There is blunting of both "
         "costophrenic angles with cephalization of the pulmonary vasculature. No pneumothorax.",
         impression="Cardiomegaly with small bilateral pleural effusions and pulmonary vascular congestion",
         procedure=("Transthoracic echocardiogram", "Left ventricular ejection fraction {n}% with global "
                    "hypokinesis and moderate mitral regurgitation", (20, 38)),
         specialty="Cardiology", exam="Jugular venous distension to the angle of the jaw, bibasilar crackles "
         "and 2+ pitting edema to the knees"),
    dict(key="dm", complaint="Polyuria, blurred vision and fatigue for 2 weeks",
         conditions=["Type 2 diabetes mellitus", "Chronic kidney disease stage 3", "Hyperlipidemia"],
         meds=["Metformin", "Empagliflozin", "Atorvastatin", "Lisinopril", "Insulin glargine"],
         labs=["HbA1c", "Fasting glucose", "eGFR", "Urine albumin-creatinine ratio"],
         labs2=["LDL cholesterol", "Triglycerides", "Vitamin B12"],
         modality="Renal ultrasound", findings="Both kidneys measure at the lower limit of normal with "
         "increased cortical echogenicity. No hydronephrosis, calculus or mass.",
         impression="Bilateral increased renal cortical echogenicity consistent with medical renal disease",
         procedure=("Dilated retinal examination", "Moderate non-proliferative retinopathy in both eyes with "
                    "{n} dot-blot hemorrhages and no macular edema", (4, 15)),
         specialty="Endocrinology", exam="Reduced monofilament sensation in both feet with intact pedal pulses"),
    dict(key="copd", complaint="Worsening cough with green sputum and wheezing for 5 days",
         conditions=["Chronic obstructive pulmonary disease", "Obstructive sleep apnea",
                     "Gastroesophageal reflux disease"],
         meds=["Tiotropium", "Albuterol", "Prednisone", "Azithromycin", "Omeprazole"],
         labs=["White blood cell count", "C-reactive protein", "Sodium"], labs2=["Hemoglobin", "Magnesium",
                                                                                  "25-hydroxyvitamin D"],
         modality="Chest X-ray", findings="The lungs are hyperinflated with flattened hemidiaphragms and "
         "increased retrosternal airspace. No focal consolidation or pleural effusion.",
         impression="Hyperinflated lungs consistent with emphysema, without focal consolidation",
         procedure=("Spirometry", "FEV1 {n}% of predicted with an FEV1/FVC ratio of 0.52 and no significant "
                    "bronchodilator response", (31, 58)),
         specialty="Pulmonology", exam="Diffuse expiratory wheezes with prolonged expiratory phase and use of "
         "accessory muscles"),
    dict(key="pna", complaint="Fever, productive cough and right-sided pleuritic chest pain for 3 days",
         conditions=["Community-acquired pneumonia", "Asthma", "Iron deficiency anemia"],
         meds=["Ceftriaxone", "Doxycycline", "Montelukast", "Ferrous sulfate", "Albuterol"],
         labs=["White blood cell count", "Procalcitonin", "Lactate", "Hemoglobin"],
         labs2=["Ferritin", "C-reactive protein", "Sodium"],
         modality="Chest X-ray", findings="There is a dense airspace opacity in the right lower lobe with air "
         "bronchograms. The left lung is clear. Heart size is normal.",
         impression="Right lower lobe consolidation consistent with lobar pneumonia",
         procedure=("Sputum culture", "Streptococcus pneumoniae isolated after {n} hours, susceptible to "
                    "ceftriaxone and doxycycline", (18, 40)),
         specialty="Primary care", exam="Bronchial breath sounds and egophony over the right lower lung field"),
    dict(key="cva", complaint="Sudden right arm weakness and slurred speech starting 2 hours before arrival",
         conditions=["Ischemic stroke", "Hypertension", "Hyperlipidemia"],
         meds=["Aspirin", "Clopidogrel", "Rosuvastatin", "Amlodipine", "Losartan"],
         labs=["LDL cholesterol", "Fasting glucose", "Platelet count"], labs2=["HbA1c", "Triglycerides", "TSH"],
         modality="CT head without contrast", findings="There is loss of gray-white differentiation in the "
         "left insular cortex. No intracranial hemorrhage, mass effect or midline shift.",
         impression="Early ischemic change in the left middle cerebral artery territory without hemorrhage",
         procedure=("Carotid duplex ultrasound", "{n}% stenosis of the left internal carotid artery with "
                    "calcified plaque", (52, 79)),
         specialty="Neurology", exam="Right facial droop, right arm drift and mild expressive aphasia"),
    dict(key="cirr", complaint="Increasing abdominal girth and confusion for 1 week",
         conditions=["Alcohol-related cirrhosis", "Esophageal varices", "Hepatic encephalopathy"],
         meds=["Lactulose", "Rifaximin", "Propranolol", "Spironolactone", "Furosemide"],
         labs=["Total bilirubin", "INR", "Albumin", "Platelet count"], labs2=["Sodium", "Creatinine", "ALT"],
         modality="Abdominal ultrasound", findings="The liver is small with a nodular contour. There is a "
         "large volume of ascites and the spleen measures 15 cm. The portal vein is patent.",
         impression="Nodular cirrhotic liver with large-volume ascites and splenomegaly",
         procedure=("Diagnostic paracentesis", "{n} mL of straw-colored fluid removed with a serum-ascites "
                    "albumin gradient of 1.6 g/dL and no evidence of infection", (1800, 4600)),
         specialty="Hepatology", exam="Tense ascites with shifting dullness, spider angiomata and asterixis"),
    dict(key="ra", complaint="Morning stiffness and swelling of both hands lasting over an hour",
         conditions=["Rheumatoid arthritis", "Osteoporosis", "Hypertension"],
         meds=["Methotrexate", "Folic acid", "Prednisone", "Alendronate", "Hydroxychloroquine"],
         labs=["Erythrocyte sedimentation rate", "C-reactive protein", "ALT"],
         labs2=["25-hydroxyvitamin D", "Hemoglobin", "Creatinine"],
         modality="X-ray of both hands", findings="There is periarticular osteopenia with marginal erosions at "
         "the second and third metacarpophalangeal joints bilaterally. Joint spaces are narrowed.",
         impression="Erosive changes at the metacarpophalangeal joints consistent with rheumatoid arthritis",
         procedure=("Bone density scan", "Lumbar spine T-score of -{n} and femoral neck T-score of -2.6",
                    (2.7, 3.6)),
         specialty="Rheumatology", exam="Symmetric synovitis of the wrists and metacarpophalangeal joints with "
         "ulnar deviation"),
    dict(key="thy", complaint="Fatigue, weight gain and low mood for 3 months",
         conditions=["Hypothyroidism", "Major depressive disorder", "Migraine"],
         meds=["Levothyroxine", "Sertraline", "Sumatriptan", "Topiramate", "Folic acid"],
         labs=["TSH", "Free T4", "Ferritin"], labs2=["Vitamin B12", "25-hydroxyvitamin D", "Hemoglobin"],
         modality="Thyroid ultrasound", findings="The thyroid gland is diffusely heterogeneous and mildly "
         "enlarged with increased vascularity. No discrete nodule is identified.",
         impression="Diffusely heterogeneous thyroid gland without a discrete nodule",
         procedure=("Depression screening questionnaire", "PHQ-9 score of {n} indicating moderately severe "
                    "symptoms without suicidal ideation", (15, 19)),
         specialty="Endocrinology", exam="Dry skin, delayed relaxation of ankle reflexes and a flat affect"),
    dict(key="mi", complaint="Crushing substernal chest pressure radiating to the left arm for 90 minutes",
         conditions=["ST-elevation myocardial infarction", "Coronary artery disease", "Type 2 diabetes mellitus"],
         meds=["Aspirin", "Ticagrelor", "Atorvastatin", "Lisinopril", "Nitroglycerin", "Metformin"],
         labs=["Troponin I", "LDL cholesterol", "HbA1c", "Creatinine"],
         labs2=["Potassium", "Magnesium", "Triglycerides"],
         modality="Chest X-ray", findings="The lungs are clear. The cardiomediastinal silhouette is within "
         "normal limits. No pleural effusion or pneumothorax.",
         impression="No acute cardiopulmonary abnormality",
         procedure=("Coronary angiography", "{n}% occlusion of the proximal left anterior descending artery "
                    "treated with one drug-eluting stent", (90, 100)),
         specialty="Cardiology", exam="Diaphoretic and anxious with regular rhythm, no murmurs and clear lungs"),
    dict(key="gout", complaint="Severe pain, redness and swelling of the right great toe for 2 days",
         conditions=["Gout", "Chronic kidney disease stage 3", "Obesity"],
         meds=["Allopurinol", "Colchicine", "Losartan", "Semaglutide", "Atorvastatin"],
         labs=["Uric acid", "eGFR", "C-reactive protein"], labs2=["Triglycerides", "Fasting glucose", "ALT"],
         modality="X-ray of the right foot", findings="There is soft tissue swelling around the first "
         "metatarsophalangeal joint with a punched-out erosion and overhanging edge. No fracture.",
         impression="Punched-out erosion at the first metatarsophalangeal joint consistent with gouty arthropathy",
         procedure=("Joint aspiration", "{n} mL of cloudy fluid containing needle-shaped negatively "
                    "birefringent crystals and no organisms on Gram stain", (2, 6)),
         specialty="Rheumatology", exam="Warm, erythematous and exquisitely tender right first "
         "metatarsophalangeal joint"),
    dict(key="afib", complaint="Palpitations and lightheadedness for 6 hours",
         conditions=["Atrial fibrillation", "Mitral stenosis", "Hypothyroidism"],
         meds=["Warfarin", "Digoxin", "Metoprolol succinate", "Levothyroxine", "Furosemide"],
         labs=["INR", "TSH", "Potassium", "Magnesium"], labs2=["BNP", "Creatinine", "Hemoglobin"],
         modality="Chest X-ray", findings="There is straightening of the left heart border with a double "
         "density behind the right heart. The lungs show mild interstitial prominence.",
         impression="Left atrial enlargement with mild interstitial pulmonary edema",
         procedure=("Electrocardiogram", "Atrial fibrillation with a ventricular rate of {n} beats per minute "
                    "and no acute ST changes", (128, 162)),
         specialty="Cardiology", exam="Irregularly irregular pulse with a low-pitched diastolic rumble at the apex"),
    dict(key="neuro", complaint="Progressive tremor, slowed walking and two falls in the past month",
         conditions=["Parkinson disease", "Benign prostatic hyperplasia", "Mild cognitive impairment"],
         meds=["Carbidopa/levodopa", "Donepezil", "Tamsulosin", "Gabapentin", "Sertraline"],
         labs=["Vitamin B12", "PSA", "TSH"], labs2=["25-hydroxyvitamin D", "Sodium", "Fasting glucose"],
         modality="MRI brain without contrast", findings="There is mild generalized cerebral volume loss with "
         "scattered periventricular white matter hyperintensities. No acute infarct or mass.",
         impression="Mild generalized volume loss and chronic small vessel ischemic change without acute infarct",
         procedure=("Cognitive assessment", "Montreal Cognitive Assessment score of {n} out of 30 with deficits "
                    "in delayed recall and visuospatial tasks", (19, 24)),
         specialty="Neurology", exam="Resting tremor of the right hand, cogwheel rigidity and a shuffling gait"),
]
FIRST = ["Maria", "James", "Aisha", "Wei", "Carlos", "Ingrid", "Tunde", "Priya", "Liam", "Sofia", "Hiro", "Elena"]
LAST = ["Okafor", "Lindqvist", "Ramirez", "Nakamura", "Petrov", "Haddad", "Mbeki", "Castellano", "Novak",
        "Fernando", "Achterberg", "Tanaka"]


def _val(rng: random.Random, lo: float, hi: float, dec: int) -> str:
    v = rng.uniform(lo, hi)
    return f"{v:.{dec}f}"


def make_patients() -> list[dict]:
    rng = random.Random(SEED)
    lasts = LAST[:]
    rng.shuffle(lasts)
    patients = []
    for i, prof in enumerate(PROFILES):
        admit = date(2026, 3, 1) + timedelta(days=rng.randrange(0, 200))
        los = rng.randrange(2, 9)
        meds = [(m, rng.choice(MEDS[m][0]), rng.choice(MEDS[m][1])) for m in prof["meds"]]

        def lab(name: str) -> dict:
            unit, lo, hi, dec, ref, _ = LABS[name]
            return {"name": name, "value": _val(rng, lo, hi, dec), "unit": unit, "ref": ref,
                    "flag": "low" if name in LOW_LABS else "high"}

        pname, ptext, prange = prof["procedure"]
        n = rng.uniform(*prange)
        n_txt = f"{n:.1f}" if isinstance(prange[0], float) else str(int(n))
        fu_weeks = rng.choice([1, 2, 3, 4, 6, 8])
        patients.append({
            "mrn": f"EVAL-{1001 + i}", "name": f"{FIRST[i]} {lasts[i]}", "sex": rng.choice(["female", "male"]),
            "dob": date(1938 + rng.randrange(0, 45), rng.randrange(1, 13), rng.randrange(1, 28)).isoformat(),
            "age": None, "profile": prof, "admit": admit, "discharge": admit + timedelta(days=los),
            "meds": meds, "labs": [lab(x) for x in prof["labs"]], "labs2": [lab(x) for x in prof["labs2"]],
            "allergy": None if i in (3, 8) else ALLERGIES[i % len(ALLERGIES)],
            "smoking": rng.choice(SMOKING), "alcohol": rng.choice(ALCOHOL), "living": rng.choice(LIVING),
            "family": FAMILY[i],
            "bp": f"{rng.randrange(98, 172)}/{rng.randrange(58, 102)}", "hr": rng.randrange(54, 118),
            "spo2": rng.randrange(88, 99), "temp": f"{rng.uniform(36.2, 39.1):.1f}",
            "weight": f"{rng.uniform(52, 118):.1f}",
            "procedure": (pname, ptext.format(n=n_txt)), "fu_weeks": fu_weeks,
            "changed_med": rng.choice(meds), "recheck_days": rng.choice([5, 7, 10, 14]),
        })
        patients[-1]["age"] = admit.year - int(patients[-1]["dob"][:4])
    return patients


def _lab_line(lab: dict) -> str:
    unit = f" {lab['unit']}" if lab["unit"] else ""
    return f"{lab['name']} {lab['value']}{unit} ({lab['flag']}; reference {lab['ref']})"


def _med_line(m: tuple[str, str, str]) -> str:
    return f"{m[0]} {m[1]} {m[2]}"


def documents(p: dict) -> dict[str, str]:
    """The six documents for one patient, keyed by filename."""
    prof = p["profile"]
    hdr = f"Patient: {p['name']}   MRN: {p['mrn']}   DOB: {p['dob']}"
    synth = "SYNTHETIC EVALUATION RECORD - NOT A REAL PATIENT"
    c = prof["conditions"]
    allergy = p["allergy"] or "No known drug allergies"
    pname, presult = p["procedure"]
    lab_date = p["discharge"] + timedelta(days=p["recheck_days"])
    clinic_date = p["discharge"] + timedelta(weeks=p["fu_weeks"])
    cm = p["changed_med"]
    others = [d for d in MEDS[cm[0]][0] if d != cm[1]]
    new_dose = others[0] if others else cm[1]
    p["new_dose"] = new_dose
    p["next_visit_months"] = 2 + (p["fu_weeks"] % 4)

    discharge = f"""{synth}

DISCHARGE SUMMARY
{hdr}
Admitted: {p['admit'].isoformat()}   Discharged: {p['discharge'].isoformat()}

Chief Complaint: {prof['complaint']}.

History of Present Illness:
{p['age']}-year-old {p['sex']} with a history of {c[1].lower()} and {c[2].lower()} who presented with
{prof['complaint'].lower()}. The symptoms were not relieved by rest or home medications.

Past Medical History:
{'; '.join(c)}.

Allergies: {allergy}.

Medications:
{chr(10).join(_med_line(m) for m in p['meds'])}

Vitals:
Blood pressure {p['bp']} mmHg, heart rate {p['hr']} beats per minute, oxygen saturation {p['spo2']}% on
room air, temperature {p['temp']} C, weight {p['weight']} kg.

Physical Exam:
{prof['exam']}.

Lab Results:
{chr(10).join(_lab_line(x) for x in p['labs'])}

Imaging:
{prof['modality']}: {prof['impression'].lower()}.

Assessment and Plan:
Admitted for {c[0].lower()}. Treated according to protocol with clinical improvement over
{(p['discharge'] - p['admit']).days} days. Discharged home in stable condition on the medications listed above.
{prof['specialty']} follow-up in {p['fu_weeks']} weeks. Repeat laboratory tests in {p['recheck_days']} days.
"""

    labs = f"""{synth}

LABORATORY REPORT
{hdr}
Collected: {lab_date.isoformat()}   Ordering department: {prof['specialty']}

Lab Results:
{chr(10).join(_lab_line(x) for x in p['labs2'])}

Recommendations:
Results outside the reference range were telephoned to the ordering clinician on
{lab_date.isoformat()}. Repeat testing is advised in {p['recheck_days'] * 2} days.
"""

    radiology = f"""{synth}

RADIOLOGY REPORT
{hdr}
Examination: {prof['modality']}   Date: {p['admit'].isoformat()}
Clinical indication: {prof['complaint']}.

Findings:
{prof['findings']}

Impression:
{prof['impression']}.
"""

    procedure = f"""{synth}

PROCEDURE NOTE
{hdr}
Date: {(p['admit'] + timedelta(days=1)).isoformat()}

Procedures:
{pname}.

Findings:
{presult}.

Plan:
Results were discussed with the patient and the {prof['specialty'].lower()} team. No immediate
complications occurred.
"""

    clinic = f"""{synth}

OUTPATIENT FOLLOW-UP NOTE
{hdr}
Visit date: {clinic_date.isoformat()}   Clinic: {prof['specialty']}

History of Present Illness:
Seen {p['fu_weeks']} weeks after hospital discharge. Reports gradual improvement and is taking all
medications as prescribed.

Social History:
{p['smoking']}. {p['alcohol']}. {p['living']}.

Family History:
{p['family']}.

Assessment:
{c[0]}, improving. {c[1]}, stable.

Plan:
Change {cm[0]} from {cm[1]} to {new_dose} {cm[2]}. Continue all other medications unchanged.
Return to the {prof['specialty'].lower()} clinic in {p['next_visit_months']} months.
"""

    meds = f"""{synth}

MEDICATION RECONCILIATION
{hdr}
Reconciled on: {p['discharge'].isoformat()} by the ward pharmacist

Allergies: {allergy}.

Medications:
{chr(10).join(f"{_med_line(m)} ({MEDS[m[0]][2]})" for m in p['meds'])}

Recommendations:
Dispense a 30-day supply. Counselled the patient on the purpose and timing of each medication.
"""
    return {"discharge_summary.txt": discharge, "laboratory_report.txt": labs, "radiology_report.txt": radiology,
            "procedure_note.txt": procedure, "clinic_follow_up.txt": clinic, "medication_reconciliation.txt": meds}


# --------------------------------------------------------------------------- suite builders
def build_corpus(patients: list[dict]) -> dict:
    out = DATA / "corpus"
    manifest = []
    for p in patients:
        docs = documents(p)
        d = out / p["mrn"]
        d.mkdir(parents=True, exist_ok=True)
        for name, text in docs.items():
            (d / name).write_text(text, encoding="utf-8", newline="\n")
        manifest.append({"mrn": p["mrn"], "full_name": p["name"], "dob": p["dob"], "sex": p["sex"],
                         "documents": [f"corpus/{p['mrn']}/{n}" for n in docs]})
    (DATA / "corpus.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"patients": len(manifest), "documents": sum(len(m["documents"]) for m in manifest)}


def build_retrieval(patients: list[dict]) -> str:
    rows = []
    for p in patients:
        documents(p)  # fills derived fields (new_dose, next_visit_months)
        prof = p["profile"]
        m1, m2 = p["meds"][0], p["meds"][-1]
        l1, l2 = p["labs"][0], p["labs2"][0]
        pname, presult = p["procedure"]
        qs = [
            (f"What dose of {m1[0].lower()} is the patient taking?", [f"{m1[0]} {m1[1]}"]),
            (f"Is the patient on a {MEDS[m2[0]][2]}?", [f"{m2[0]} {m2[1]}"]),
            (f"What was the {l1['name']} result during the admission?", [f"{l1['name']} {l1['value']}"]),
            (f"What did the {LABS[l2['name']][5]} test show after discharge?", [f"{l2['name']} {l2['value']}"]),
            ("Does the patient have any drug allergies?", [p["allergy"] or "No known drug allergies"]),
            (f"What did the {prof['modality'].lower()} show?", [prof["impression"], prof["impression"].lower()]),
            ("Why did the patient come to the hospital?", [prof["complaint"]]),
            (f"What were the results of the {pname.lower()}?", [presult]),
            ("Does the patient smoke or drink alcohol?", [p["smoking"]]),
            ("Is there any relevant family history?", [p["family"]]),
            ("What were the blood pressure and oxygen saturation?", [f"Blood pressure {p['bp']}"]),
            ("Which medication dose was changed at the follow-up visit?",
             [f"Change {p['changed_med'][0]} from {p['changed_med'][1]} to {p['new_dose']}"]),
            ("When should the patient return to clinic?", [f"clinic in {p['next_visit_months']} months"]),
            ("What were the physical examination findings?", [prof["exam"]]),
        ]
        rows += [{"query": q, "relevant_contains": gold, "mrn": p["mrn"]} for q, gold in qs]
    _write_jsonl("retrieval", rows)
    return (f"{len(rows)} clinician-style questions over {len(patients) * 6} synthetic records for "
            f"{len(patients)} fictional patients, each searched within that patient's record")


def build_extraction(patients: list[dict]) -> str:
    rows = []
    for p in patients:
        docs = documents(p)
        conds = p["profile"]["conditions"]
        rows.append({"text": docs["discharge_summary.txt"], "expected": {
            "medications": [m[0] for m in p["meds"]], "conditions": conds,
            "allergies": [p["allergy"].split(" (")[0]] if p["allergy"] else []}})
        rows.append({"text": docs["clinic_follow_up.txt"], "expected": {
            "medications": [p["changed_med"][0]], "conditions": conds[:2]}})
    _write_jsonl("extraction", rows)
    return (f"{len(rows)} synthetic discharge summaries and clinic notes with known medications, "
            "conditions and allergies")


def build_groundedness(patients: list[dict]) -> str:
    rng = random.Random(SEED + 1)
    rows = []
    for p in patients:
        prof = p["profile"]
        m1, m2, m3 = p["meds"][0], p["meds"][1], p["meds"][2]
        l1, l2 = p["labs"][0], p["labs"][1]
        sources = (f"[S1] Medications: {'; '.join(_med_line(m) for m in p['meds'])}\n\n"
                   f"[S2] Lab Results: {'; '.join(_lab_line(x) for x in p['labs'])}\n\n"
                   f"[S3] Imaging: {prof['modality']}: {prof['impression'].lower()}.")
        unit = lambda x: f" {x['unit']}" if x["unit"] else ""  # noqa: E731
        good1 = (f"The patient takes {m1[0].lower()} {m1[1]} {m1[2]} and {m2[0].lower()} {m2[1]} {m2[2]} [S1]. "
                 f"{l1['name']} was {l1['value']}{unit(l1)}, which is {l1['flag']} [S2].")
        good2 = (f"The {prof['modality'].lower()} showed {prof['impression'].lower()} [S3]. "
                 f"{l2['name']} was {l2['value']}{unit(l2)} against a reference of {l2['ref']} [S2]. "
                 f"{m3[0]} {m3[1]} {m3[2]} is on the medication list [S1].")
        wrong_dose = rng.choice([d for d in ["15 mg", "60 mg", "120 mg", "250 mg", "750 mg"] if d != m1[1]])
        wrong_val = _val(rng, LABS[l1["name"]][1] * 2.5, LABS[l1["name"]][2] * 4, LABS[l1["name"]][3])
        absent = rng.choice([m for m in MEDS if m not in prof["meds"]])
        bad1 = (f"The patient takes {m1[0].lower()} {wrong_dose} three times daily [S1]. "
                f"{l1['name']} was {wrong_val}{unit(l1)} [S2].")
        other = rng.choice([q for q in PROFILES if q["key"] != prof["key"] and q["impression"] != prof["impression"]])
        bad2 = (f"The patient is also prescribed {absent.lower()} {MEDS[absent][0][0]} {MEDS[absent][1][0]} [S1]. "
                f"Imaging showed {other['impression'].lower()} [S3]. "
                f"{l2['name']} was within the normal range [S2].")
        rows += [{"sources": sources, "answer": a, "label": lab}
                 for a, lab in ((good1, 1), (good2, 1), (bad1, 0), (bad2, 0))]
    _write_jsonl("groundedness", rows)
    return (f"{len(rows)} answers over synthetic sources, half faithful and half with altered doses, "
            "lab values, findings or invented medications")


def build_ocr(patients: list[dict]) -> str:
    """Render records to page images and degrade them like an office scan (skew, blur, noise,
    JPEG artefacts). The ground truth is the text that was rendered."""
    import numpy as np
    import pymupdf as fitz
    from PIL import Image, ImageFilter

    rng = random.Random(SEED + 2)
    nprng = np.random.default_rng(SEED + 2)
    scans = DATA / "scans"
    scans.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, p in enumerate(patients):
        docs = documents(p)
        for j, name in enumerate(("discharge_summary.txt", "laboratory_report.txt")):
            text = "\n".join(line.strip() for line in docs[name].splitlines())
            pdf = fitz.open()
            page = pdf.new_page(width=595, height=842)
            font = ("helv", "tiro", "cour")[(i + j) % 3]
            size = 10.5 if font != "cour" else 9.5
            left = page.insert_textbox(fitz.Rect(54, 54, 541, 800), text, fontsize=size, fontname=font,
                                       lineheight=1.35)
            if left < 0:
                raise RuntimeError(f"{name} does not fit on one page")
            pix = page.get_pixmap(dpi=rng.choice([150, 170, 200]), colorspace=fitz.csGRAY)
            img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            img = img.rotate(rng.uniform(-1.2, 1.2), resample=Image.BICUBIC, fillcolor=255, expand=False)
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
            arr = np.asarray(img, dtype=np.float32) * rng.uniform(0.86, 0.97) + rng.uniform(4, 18)
            arr += nprng.normal(0, rng.uniform(4, 10), arr.shape)
            img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=rng.randrange(45, 75))
            fname = f"scans/{p['mrn']}_{j + 1}.png"
            Image.open(io.BytesIO(buf.getvalue())).save(DATA / fname, format="PNG")
            rows.append({"file": fname, "text": text})
    _write_jsonl("ocr", rows)
    return (f"{len(rows)} synthetic record pages rendered in 3 typefaces at 150-200 dpi and degraded with "
            "skew, blur, noise and JPEG artefacts")


def build_llm_qa(n: int = 150) -> str | None:
    src = RAW / "medqa_test.jsonl"
    if not src.exists():
        print("llm_qa: datasets/_raw/medqa_test.jsonl not found, skipping")
        return None
    items = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(SEED + 3).shuffle(items)
    rows = [{"question": r["question"], "options": r["options"], "answer": r["answer_idx"]} for r in items[:n]]
    _write_jsonl("llm_qa", rows)
    return f"{len(rows)} questions sampled (fixed seed) from the {len(items)}-question MedQA-USMLE 4-option test split"


NIH_LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis",
              "Hernia", "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"]


def nih_rows(split_file: str) -> list[dict]:
    """Label rows for the images that are both in images_001.zip and in the given official split."""
    wanted = set((RAW / split_file).read_text().split())
    with zipfile.ZipFile(RAW / "images_001.zip") as z:
        members = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".png")}
    rows = []
    with (RAW / "Data_Entry_2017_v2020.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            name = r["Image Index"]
            if name in members and name in wanted:
                found = set(r["Finding Labels"].split("|"))
                rows.append({"file": name, "member": members[name], "patient": r["Patient ID"],
                             **{lab: int(lab in found) for lab in NIH_LABELS}})
    return rows


def build_imaging() -> str | None:
    need = ["images_001.zip", "Data_Entry_2017_v2020.csv", "test_list.txt"]
    if any(not (RAW / f).exists() for f in need):
        print(f"imaging: need {need} under datasets/_raw/, skipping")
        return None
    rows = nih_rows("test_list.txt")
    out = DATA / "cxr"
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RAW / "images_001.zip") as z:
        for r in rows:
            target = out / r["file"]
            if not target.exists():
                target.write_bytes(z.read(r["member"]))
    with (DATA / "imaging.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", *NIH_LABELS])
        for r in rows:
            w.writerow([f"cxr/{r['file']}", *(r[lab] for lab in NIH_LABELS)])
    patients = len({r["patient"] for r in rows})
    return (f"{len(rows)} NIH ChestX-ray14 images from {patients} patients on the official test list "
            "(patient-disjoint from train/val), radiology-report-mined labels")


def _write_jsonl(name: str, rows: list[dict]) -> None:
    (DATA / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                        encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["corpus", "retrieval", "extraction", "groundedness", "ocr", "llm_qa",
                                       "imaging"])
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    patients = make_patients()
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    builders = {
        "corpus": lambda: build_corpus(patients) and None,
        "retrieval": lambda: build_retrieval(patients),
        "extraction": lambda: build_extraction(patients),
        "groundedness": lambda: build_groundedness(patients),
        "ocr": lambda: build_ocr(patients),
        "llm_qa": build_llm_qa,
        "imaging": build_imaging,
    }
    for name, fn in builders.items():
        if args.only and args.only != name:
            continue
        note = fn()
        if note:
            manifest[name] = note
            print(f"{name}: {note}")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
