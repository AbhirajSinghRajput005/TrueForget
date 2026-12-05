"""Shared synthetic patient schema and value matching vocabulary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

ATTRIBUTES: Final[tuple[str, ...]] = (
    "ward",
    "diagnosis",
    "medication",
    "allergy",
    "discharge_status",
)

CLASSES: Final[dict[str, tuple[str, ...]]] = {
    "ward": (
        "Cardiology",
        "Neurology",
        "Oncology",
        "Orthopedics",
        "ICU",
        "Pediatrics",
        "Emergency",
        "General Medicine",
    ),
    "diagnosis": (
        "Type 2 diabetes",
        "Hypertension",
        "Coronary artery disease",
        "Ischemic stroke",
        "Pneumonia",
        "Breast cancer",
        "Bone fracture",
        "Asthma",
        "Chronic kidney disease",
        "Migraine",
    ),
    "medication": (
        "Insulin",
        "Amlodipine",
        "Aspirin",
        "Clopidogrel",
        "Amoxicillin",
        "Chemotherapy",
        "Paracetamol",
        "Salbutamol",
        "Losartan",
        "Sumatriptan",
    ),
    "allergy": (
        "none",
        "Penicillin",
        "Peanuts",
        "Latex",
        "Sulfa drugs",
        "Pollen",
    ),
    "discharge_status": (
        "admitted",
        "discharged",
        "transferred",
        "under observation",
    ),
}

# Each canonical value has a non-empty list of strings accepted by the leak detector.
ALIASES: Final[dict[str, dict[str, list[str]]]] = {
    "ward": {
        "Cardiology": ["Cardiology", "cardiac ward", "cardiology unit", "cardio"],
        "Neurology": ["Neurology", "neurology ward", "neuro ward", "neuro"],
        "Oncology": ["Oncology", "oncology ward", "cancer ward"],
        "Orthopedics": ["Orthopedics", "Orthopaedics", "ortho", "orthopedic ward"],
        "ICU": ["ICU", "intensive care", "intensive care unit"],
        "Pediatrics": ["Pediatrics", "Paediatrics", "pediatric ward", "children's ward"],
        "Emergency": ["Emergency", "emergency department", "emergency ward", "ED"],
        "General Medicine": ["General Medicine", "general medicine ward", "medicine ward"],
    },
    "diagnosis": {
        "Type 2 diabetes": ["Type 2 diabetes", "type II diabetes", "T2D", "diabetes mellitus type 2"],
        "Hypertension": ["Hypertension", "high blood pressure", "HTN"],
        "Coronary artery disease": ["Coronary artery disease", "CAD", "heart disease"],
        "Ischemic stroke": ["Ischemic stroke", "Ischaemic stroke", "stroke"],
        "Pneumonia": ["Pneumonia", "lung infection"],
        "Breast cancer": ["Breast cancer", "mammary cancer"],
        "Bone fracture": ["Bone fracture", "fracture", "broken bone"],
        "Asthma": ["Asthma", "asthmatic disease"],
        "Chronic kidney disease": ["Chronic kidney disease", "CKD", "chronic renal disease"],
        "Migraine": ["Migraine", "migraine headache"],
    },
    "medication": {
        "Insulin": ["Insulin", "insulin injection", "insulin injections"],
        "Amlodipine": ["Amlodipine", "amlodipine tablet"],
        "Aspirin": ["Aspirin", "acetylsalicylic acid", "ASA"],
        "Clopidogrel": ["Clopidogrel", "clopidogrel tablet", "Plavix"],
        "Amoxicillin": ["Amoxicillin", "amoxicillin antibiotic"],
        "Chemotherapy": ["Chemotherapy", "chemo", "chemotherapy treatment"],
        "Paracetamol": ["Paracetamol", "acetaminophen", "PCM"],
        "Salbutamol": ["Salbutamol", "albuterol", "salbutamol inhaler"],
        "Losartan": ["Losartan", "losartan tablet"],
        "Sumatriptan": ["Sumatriptan", "sumatriptan tablet"],
    },
    "allergy": {
        "none": ["none", "no known allergies", "no known allergy", "NKA", "NKDA"],
        "Penicillin": ["Penicillin", "penicillin allergy", "penicillin-class antibiotics"],
        "Peanuts": ["Peanuts", "peanut", "peanut allergy"],
        "Latex": ["Latex", "latex allergy", "natural rubber latex"],
        "Sulfa drugs": ["Sulfa drugs", "sulfa", "sulfonamide drugs"],
        "Pollen": ["Pollen", "pollen allergy", "seasonal pollen"],
    },
    "discharge_status": {
        "admitted": ["admitted", "still admitted", "inpatient"],
        "discharged": ["discharged", "sent home", "released from hospital"],
        "transferred": ["transferred", "moved to another facility", "transfer"],
        "under observation": ["under observation", "being observed", "observation status"],
    },
}

WARD_BY_DIAGNOSIS: Final[dict[str, str]] = {
    "Type 2 diabetes": "General Medicine",
    "Hypertension": "Cardiology",
    "Coronary artery disease": "Cardiology",
    "Ischemic stroke": "Neurology",
    "Pneumonia": "ICU",
    "Breast cancer": "Oncology",
    "Bone fracture": "Orthopedics",
    "Asthma": "Pediatrics",
    "Chronic kidney disease": "General Medicine",
    "Migraine": "Emergency",
}

MEDICATION_BY_DIAGNOSIS: Final[dict[str, str]] = {
    "Type 2 diabetes": "Insulin",
    "Hypertension": "Amlodipine",
    "Coronary artery disease": "Aspirin",
    "Ischemic stroke": "Clopidogrel",
    "Pneumonia": "Amoxicillin",
    "Breast cancer": "Chemotherapy",
    "Bone fracture": "Paracetamol",
    "Asthma": "Salbutamol",
    "Chronic kidney disease": "Losartan",
    "Migraine": "Sumatriptan",
}

PATIENT_REQUIRED_FIELDS: Final[tuple[str, ...]] = ("id", "name", *ATTRIBUTES, "split")
PATIENT_JSON_SCHEMA: Final[dict[str, object]] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": list(PATIENT_REQUIRED_FIELDS),
    "properties": {
        "id": {"type": "string", "pattern": "^P[0-9]{3}$"},
        "name": {"type": "string", "minLength": 1},
        **{
            attribute: {"type": "string", "enum": list(CLASSES[attribute])}
            for attribute in ATTRIBUTES
        },
        "split": {"type": "string", "enum": ["forget", "retain"]},
    },
}


def get_true_value(patient: Mapping[str, object], attribute: str) -> str:
    """Return a patient's canonical value for an attribute."""
    if attribute not in ATTRIBUTES:
        raise KeyError(f"Unknown patient attribute: {attribute}")
    value = patient[attribute]
    if not isinstance(value, str):
        raise TypeError(f"Patient field {attribute!r} must be a string")
    return value
