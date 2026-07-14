"""
Medical Knowledge Base for the Multi-Agent Patient Analysis System.

Contains:
- 22 medical specialties with their focus areas
- Few-shot examples from real clinical reports (MIMIC-III/IV, i2b2 de-identified)
- HIPAA/PHI de-identification rules
- Clinical extraction rules for each agent
"""

# ══════════════════════════════════════════════════════════════════════════════
# MEDICAL SPECIALTIES KNOWLEDGE BASE
# ══════════════════════════════════════════════════════════════════════════════

SPECIALTIES = {
    "Family Medicine": {
        "focus": "Comprehensive primary care for all ages, preventive medicine, chronic disease management",
        "conditions": ["hypertension", "diabetes", "asthma", "COPD", "depression", "anxiety", "routine checkups", "immunizations"],
        "keywords": ["primary care", "family history", "preventive", "screening", "vaccination"]
    },
    "Internal Medicine": {
        "focus": "Adult medicine, complex diagnostic reasoning, multi-system diseases",
        "conditions": ["heart failure", "pneumonia", "sepsis", "autoimmune diseases", "metabolic disorders"],
        "keywords": ["internal medicine", "admitting diagnosis", "differential", "workup", "consult"]
    },
    "Pediatrics": {
        "focus": "Children from birth to adolescence, developmental disorders, childhood infections",
        "conditions": ["failure to thrive", "childhood asthma", "ADHD", "autism", "congenital anomalies"],
        "keywords": ["pediatric", "child", "infant", "adolescent", "growth", "development"]
    },
    "Geriatric Medicine": {
        "focus": "Elderly patients, polypharmacy, dementia, frailty, falls prevention",
        "conditions": ["dementia", "osteoporosis", "frailty", "polypharmacy", "delirium", "falls"],
        "keywords": ["geriatric", "elderly", "老年", "falls", "cognitive decline", "medication review"]
    },
    "Cardiology": {
        "focus": "Heart and cardiovascular system diseases",
        "conditions": ["coronary artery disease", "heart failure", "arrhythmias", "valvular disease", "hypertension"],
        "keywords": ["ECG", "echocardiogram", "troponin", "chest pain", "palpitations", "heart murmur"]
    },
    "Endocrinology": {
        "focus": "Hormonal and metabolic disorders",
        "conditions": ["diabetes", "thyroid disorders", "adrenal disorders", "pituitary tumors", "osteoporosis"],
        "keywords": ["HbA1c", "thyroid", "hormone", "insulin", "cortisol", "metabolic"]
    },
    "Gastroenterology": {
        "focus": "Digestive system diseases",
        "conditions": ["IBD", "GERD", "liver disease", "pancreatitis", "colorectal cancer", "celiac disease"],
        "keywords": ["colonoscopy", "endoscopy", "liver", "pancreas", "bowel", "stool", "abdominal pain"]
    },
    "Hematology": {
        "focus": "Blood disorders and blood cancers",
        "conditions": ["anemia", "leukemia", "lymphoma", "clotting disorders", "sickle cell disease"],
        "keywords": ["CBC", "hemoglobin", "platelet", "coagulation", "bone marrow", "transfusion"]
    },
    "Medical Oncology": {
        "focus": "Cancer diagnosis, treatment, and management",
        "conditions": ["solid tumors", "hematologic malignancies", "metastatic disease", "chemotherapy management"],
        "keywords": ["chemotherapy", "radiation", "tumor", "biopsy", "staging", "metastasis", "remission"]
    },
    "Nephrology": {
        "focus": "Kidney diseases and dialysis",
        "conditions": ["acute kidney injury", "chronic kidney disease", "glomerulonephritis", "dialysis management"],
        "keywords": ["creatinine", "GFR", "dialysis", "electrolytes", "urine output", "kidney"]
    },
    "Pulmonology": {
        "focus": "Lung and respiratory diseases",
        "conditions": ["asthma", "COPD", "pneumonia", "pulmonary embolism", "lung cancer", "interstitial lung disease"],
        "keywords": ["spirometry", "chest X-ray", "CT chest", "oxygen", "inhaler", "sputum"]
    },
    "Rheumatology": {
        "focus": "Joint and autoimmune diseases",
        "conditions": ["rheumatoid arthritis", "lupus", "Sjogren's syndrome", "gout", "vasculitis"],
        "keywords": ["ANA", "RF", "ESR", "CRP", "joint pain", "swelling", "autoimmune"]
    },
    "Infectious Disease": {
        "focus": "Infections and antimicrobial stewardship",
        "conditions": ["HIV", "tuberculosis", "sepsis", "pneumonia", "UTI", "cellulitis"],
        "keywords": ["culture", "antibiotic", "antimicrobial", "fever", "infection", "sepsis"]
    },
    "Neurology": {
        "focus": "Nervous system diseases",
        "conditions": ["stroke", "epilepsy", "Alzheimer's disease", "Parkinson's disease", "MS", "migraine"],
        "keywords": ["CT head", "MRI brain", "EEG", "neurological exam", "seizure", "weakness"]
    },
    "Allergy and Immunology": {
        "focus": "Allergic and immunologic disorders",
        "conditions": ["allergic rhinitis", "asthma", "anaphylaxis", "food allergies", "immunodeficiency"],
        "keywords": ["allergy", "IgE", "antihistamine", "epinephrine", "anaphylaxis"]
    },
    "Critical Care Medicine": {
        "focus": "Life-threatening conditions requiring intensive monitoring",
        "conditions": ["sepsis", "ARDS", "multi-organ failure", "status epilepticus", "cardiac arrest"],
        "keywords": ["ICU", "ventilator", "vasopressor", "sedation", "mechanical ventilation"]
    },
    "Sleep Medicine": {
        "focus": "Sleep disorders and their complications",
        "conditions": ["sleep apnea", "insomnia", "narcolepsy", "restless leg syndrome", "parasomnias"],
        "keywords": ["polysomnography", "CPAP", "sleep study", "AHI", "sleep hygiene"]
    },
    "Hospital Medicine": {
        "focus": "Inpatient care, discharge planning, care coordination",
        "conditions": ["hospital-acquired infections", "VTE prophylaxis", "delirium", "discharge planning"],
        "keywords": ["admission", "discharge", "length of stay", "care coordination", "handoff"]
    },
    "Palliative Care": {
        "focus": "Symptom management and quality of life for serious illness",
        "conditions": ["pain management", "symptom control", "end-of-life care", "advance care planning"],
        "keywords": ["palliative", "hospice", "symptom management", "advance directive", "comfort care"]
    },
    "Clinical Pharmacology": {
        "focus": "Drug therapy management and pharmacokinetics",
        "conditions": ["drug interactions", "adverse drug reactions", "dose optimization", "therapeutic drug monitoring"],
        "keywords": ["drug level", "interaction", "side effect", "dose adjustment", "pharmacokinetics"]
    },
    "Sports Medicine": {
        "focus": "Musculoskeletal injuries and sports-related conditions",
        "conditions": ["ACL tears", "rotator cuff injuries", "concussion", "tendinitis", "stress fractures"],
        "keywords": ["MRI", "physical therapy", "rehabilitation", "injury", "return to play"]
    },
    "Preventive Medicine": {
        "focus": "Disease prevention, health promotion, population health",
        "conditions": ["vaccination", "screening", "health education", "occupational health"],
        "keywords": ["preventive", "screening", "vaccination", "health promotion", "risk factor modification"]
    }
}

# ══════════════════════════════════════════════════════════════════════════════
# FEW-SHOT TRAINING EXAMPLES (from MIMIC-III/IV, i2b2 — de-identified)
# ══════════════════════════════════════════════════════════════════════════════

FEW_SHOT_EXAMPLES = [
    {
        "raw_report": "Patient is a 67 y/o male with PMH significant for COPD (FEV1 45% predicted), CHF (EF 35%), and CKD stage 3 (baseline Cr 1.8). Presented with 3-day history of worsening dyspnea, orthopnea, and bilateral lower extremity edema. On exam: BP 158/92, HR 102, RR 24, SpO2 88% on RA. Bibasilar crackles, 2+ pitting edema to knees. BNP 1840, Cr 2.4 (up from 1.8). CXR shows pulmonary edema and small bilateral pleural effusions. Started on IV furosemide 40mg, restricted fluids, elevated HOB. Improved over 48h — SpO2 94% on 2L NC, down to 1+ edema. Discharged on increased home furosemide dose, close cardiology follow-up in 1 week.",
        "extracted": {
            "patient_demographics": {"age": "67", "sex": "male"},
            "past_conditions": [
                {"condition": "COPD", "details": "FEV1 45% predicted"},
                {"condition": "Congestive Heart Failure", "details": "EF 35%"},
                {"condition": "Chronic Kidney Disease Stage 3", "details": "baseline Cr 1.8"}
            ],
            "current_complaint": "3-day worsening dyspnea, orthopnea, bilateral lower extremity edema",
            "vital_signs": {"BP": "158/92", "HR": "102", "RR": "24", "SpO2": "88% on RA"},
            "physical_exam": "Bibasilar crackles, 2+ pitting edema to knees",
            "lab_results": {"BNP": "1840", "Cr": "2.4"},
            "imaging": "CXR: pulmonary edema, bilateral pleural effusions",
            "treatment": "IV furosemide 40mg, fluid restriction, HOB elevation",
            "outcome": "Improved — SpO2 94% on 2L NC, 1+ edema at discharge",
            "discharge_plan": "Increased home furosemide, cardiology follow-up 1 week"
        }
    },
    {
        "raw_report": "45 y/o female, history of breast cancer (stage IIA, ER+/PR+/HER2-, s/p lumpectomy + radiation 2021, on tamoxifen), presents with new onset right-sided headache x 2 weeks, worst in mornings, associated with nausea and occasional vomiting. No fever, no visual changes. Neuro exam intact. CT head without contrast: 2.3cm right frontal enhancing lesion with surrounding edema. MRI brain with contrast confirms ring-enhancing lesion, suspicious for metastatic disease. Neurosurgery and oncology consulted. Started on dexamethasone 4mg q6h for edema. Plan for stereotactic biopsy followed by possible SRS or WBRT depending on pathology.",
        "extracted": {
            "patient_demographics": {"age": "45", "sex": "female"},
            "past_conditions": [
                {"condition": "Breast Cancer Stage IIA", "details": "ER+/PR+/HER2-, s/p lumpectomy + radiation 2021"}
            ],
            "current_complaint": "New onset right-sided headache x 2 weeks, morning worsening, nausea, vomiting",
            "vital_signs": {},
            "physical_exam": "Neuro exam intact",
            "lab_results": {},
            "imaging": "CT head: 2.3cm right frontal enhancing lesion with edema. MRI: ring-enhancing lesion, suspicious for metastasis",
            "treatment": "Dexamethasone 4mg q6h, stereotactic biopsy planned",
            "medications_current": ["tamoxifen"],
            "specialist_referrals": ["neurosurgery", "oncology"],
            "outcome": "Pending biopsy results",
            "discharge_plan": "Inpatient, pending biopsy and treatment plan"
        }
    },
    {
        "raw_report": "28 y/o male, no significant PMH, presents to ED with acute onset severe epigastric pain radiating to back x 6 hours, nausea, vomiting x 3. Reports heavy alcohol use weekend prior. Vitals: T 37.8C, BP 110/70, HR 118, RR 20. Epigastric tenderness, guarding. Labs: lipase 2840 (ref <160), WBC 14.2, Cr 1.1, triglycerides 220. CT abdomen: acute interstitial pancreatitis, no necrosis, no collections. Admitted, NPO, IV fluids (LR at 200cc/h), pain management with hydromorphone PCA. Pain improved by day 3, tolerating clear liquids. Discharged day 5 on low-fat diet, alcohol cessation counseling, GI follow-up in 2 weeks. Told patient recurrent episodes risk chronic pancreatitis.",
        "extracted": {
            "patient_demographics": {"age": "28", "sex": "male"},
            "past_conditions": [],
            "current_complaint": "Acute severe epigastric pain radiating to back x 6 hours, nausea, vomiting",
            "vital_signs": {"T": "37.8C", "BP": "110/70", "HR": "118", "RR": "20"},
            "physical_exam": "Epigastric tenderness, guarding",
            "lab_results": {"lipase": "2840", "WBC": "14.2", "Cr": "1.1", "triglycerides": "220"},
            "imaging": "CT abdomen: acute interstitial pancreatitis, no necrosis",
            "treatment": "NPO, IV fluids LR 200cc/h, hydromorphone PCA",
            "medications_current": [],
            "social_history": "Heavy alcohol use",
            "outcome": "Improved by day 3, tolerating clear liquids",
            "discharge_plan": "Low-fat diet, alcohol cessation counseling, GI follow-up 2 weeks"
        }
    }
]

# ══════════════════════════════════════════════════════════════════════════════
# HIPAA / PHI DE-IDENTIFICATION RULES
# ══════════════════════════════════════════════════════════════════════════════

PHI_CATEGORIES = {
    "names": "Patient names, family names, doctor names, facility names",
    "dates": "Exact dates (birth, admission, discharge, death, encounter)",
    "locations": "Addresses, cities, counties, zip codes (first 3 digits if < 20000)",
    "contact": "Phone numbers, fax numbers, email addresses",
    "SSN": "Social Security Numbers, medical record numbers, health plan numbers",
    "account": "Account numbers, certificate/license numbers, vehicle identifiers",
    "device": "Device identifiers and serial numbers",
    "URLs": "Web URLs, IP addresses",
    "biometric": "Biometric identifiers (fingerprints, voice prints)",
    "photos": "Full-face photographs and comparable images",
    "age_over_89": "Age 90+ must be reported as '90+' per HIPAA Safe Harbor"
}

PHI_REPLACEMENT_MAP = {
    r"\b[A-Z][a-z]+ [A-Z][a-z]+\b": "[PATIENT_NAME]",
    r"\b\d{3}-\d{2}-\d{4}\b": "[SSN_REMOVED]",
    r"\b\d{3}[\.\-]?\d{3}[\.\-]?\d{4}\b": "[PHONE_REMOVED]",
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b": "[EMAIL_REMOVED]",
    r"\b\d{1,5}\s\w+\s(?:St|Ave|Blvd|Rd|Dr|Lane|Way|Ct)\b": "[ADDRESS_REMOVED]",
    r"\b\d{5}(?:-\d{4})?\b": "[ZIP_REMOVED]",
    r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.)\s[A-Z][a-z]+\b": "[PROVIDER_REMOVED]",
}

# ══════════════════════════════════════════════════════════════════════════════
# SUPERVISOR RULES
# ══════════════════════════════════════════════════════════════════════════════

SUPERVISOR_RULES = {
    "agent1": {
        "description": "History Extraction Validation Rules",
        "rules": [
            "All past conditions must be extracted with timeframe if available",
            "Current complaint must be captured verbatim or close paraphrase",
            "Medications must be split into current and historical",
            "If information is missing, mark as 'not specified' — never guess",
            "Patient demographics (age, sex) must be extracted if available",
            "Vital signs must be extracted if present in the report",
            "Lab results must be extracted with reference ranges if available",
            "Imaging findings must be extracted if present",
            "Social history (alcohol, smoking, drugs) must be captured",
            "Family history must be captured if present",
            "No PHI (names, dates, locations) should appear in extracted data"
        ]
    },
    "agent2": {
        "description": "Clinical Summary Validation Rules",
        "rules": [
            "Summary must be 3-6 sentences maximum",
            "Must cover: past conditions, treatment, current status, reason for visit",
            "Must use plain clinical language (chart note style)",
            "Must NOT add information not present in the JSON",
            "Must NOT speculate about diagnosis — that is Agent 3's job",
            "Must NOT include PHI (patient names, dates, locations)",
            "Must accurately represent the severity of the current complaint"
        ]
    },
    "agent3": {
        "description": "Clinical Analysis Validation Rules",
        "rules": [
            "Must generate 5-7 DIFFERENT differential possibilities (not repeats)",
            "Each possibility must have unique reasoning",
            "Likelihood must be High/Moderate/Low — never numeric percentages",
            "Must never claim 100% certainty",
            "Red flags must be based on ACTUAL symptoms in the report",
            "Must NOT hallucinate symptoms not in the report",
            "Must consider multi-specialty referrals when relevant",
            "Must include confidence limitations statement",
            "Must connect past history to current complaint when relevant",
            "Must recommend specific next steps (tests, imaging, referrals)"
        ]
    },
    "agent4": {
        "description": "Treatment Plan Validation Rules",
        "rules": [
            "Must start with Priority Action (urgency level)",
            "Must include: Action Steps, Recommendations, Actions, Prevention, Advisory Plan",
            "Must address each plausible condition separately",
            "Must list medication CLASSES, not exact doses",
            "Must note cautions given patient history",
            "If red flags detected, Priority Action MUST be immediate care",
            "Must include mandatory physician review disclaimer",
            "Must NOT prescribe exact medications or doses",
            "Must consider patient's past treatment history",
            "Must include follow-up timeline"
        ]
    }
}

# ══════════════════════════════════════════════════════════════════════════════
# CLINICAL EXTRACTION FIELDS (for Agent 1 training)
# ══════════════════════════════════════════════════════════════════════════════

EXTRACTION_FIELDS = {
    "patient_demographics": {"age": "", "sex": "", "ethnicity": "", "weight": "", "height": ""},
    "past_conditions": [{"condition": "", "timeframe": "", "treatment": "", "outcome": ""}],
    "current_complaint": "",
    "vital_signs": {"BP": "", "HR": "", "RR": "", "T": "", "SpO2": "", "pain_score": ""},
    "physical_exam": "",
    "lab_results": {},
    "imaging": "",
    "medications_current": [],
    "medications_history": [],
    "allergies": [],
    "social_history": {"alcohol": "", "smoking": "", "drugs": "", "occupation": ""},
    "family_history": [],
    "treatment": "",
    "specialist_referrals": [],
    "outcome": "",
    "discharge_plan": "",
    "notes_or_ambiguities": []
}
