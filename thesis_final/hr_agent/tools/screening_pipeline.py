"""Tool: Run the full screening pipeline (extraction → features → ML → explanation)."""

import json
import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from google import genai

logger = logging.getLogger(__name__)

_BASE_DIR = Path(__file__).resolve().parent.parent.parent
_MODELS_DIR = _BASE_DIR / "models"
_DATA_DIR = _BASE_DIR / "data"

# Feature importance ranking from Random Forest (used for question prioritization)
_FEATURE_IMPORTANCE = {
    "skill_match_ratio": 0.253,
    "skill_match_count": 0.141,
    "cv_it_years": 0.129,
    "experience_gap": 0.113,
    "education_gap": 0.058,
    "nice_skill_match": 0.052,
    "experience_meets_req": 0.046,
    "job_seniority": 0.043,
    "project_complexity": 0.040,
    "career_progression": 0.034,
    "company_count": 0.032,
    "has_leadership": 0.027,
    "certifications_count": 0.023,
}

# Question templates for low-confidence features
_QUESTION_TEMPLATES = {
    "skill_match_ratio": "What are the main technical skills you use most often and in which projects have you applied them?",
    "skill_match_count": "Can you tell me which of the required skills for this position ({required_skills}) you have used in practice?",
    "cv_it_years": "Approximately how many years of experience in IT do you have in total?",
    "experience_gap": "Does your experience fully cover the requirements of the position or are you at a more junior level?",
    "education_gap": "What is the highest level of education you have completed? (e.g., High School, Bachelor's, Master's, PhD)",
    "nice_skill_match": "Besides the core skills, do you have experience with any of these: {nice_skills}?",
    "experience_meets_req": "How many years of experience do you have in roles related to the position you selected?",
    "has_leadership": "Have you ever taken on a coordination or leadership role in a team or project?",
    "certifications_count": "Do you have any professional certifications related to your field?",
    "career_progression": "How would you describe your career progression so far?",
    "company_count": "How many different companies or teams have you worked with?",
    "project_complexity": "Can you describe a project where you had a significant role and what exactly you undertook?",
}

# Confidence threshold for triggering questions
_CONFIDENCE_THRESHOLD = 0.7
_MAX_QUESTIONS = 5
_MIN_QUESTIONS = 2  # Fallback: always ask at least this many questions

# Extraction prompt for Gemini
_EXTRACTION_PROMPT = """Analyze the following CV and extract structured information in JSON format.

For each field, provide:
- "value": the value you extracted
- "confidence": a number 0.0-1.0 indicating how confident you are in the extraction

Fields to extract:

1. "skills": list of technical skills (e.g., Python, React, SQL)
2. "it_experience_years": total years of experience in IT (number)
3. "education_level": education level (0=High School, 1=Bachelor's, 2=Master's, 3=PhD)
4. "has_leadership": whether they have leadership/coordination experience (true/false)
5. "certifications_count": number of certifications
6. "career_progression": career progression (1=stagnant, 2=slow, 3=normal, 4=good, 5=excellent)
7. "company_count": number of companies they've worked at
8. "project_complexity": project complexity (1=very simple, 2=simple, 3=medium, 4=complex, 5=very complex)

Respond ONLY with JSON, no other text. Example format:
{{
  "skills": {{"value": ["Python", "SQL", "Docker"], "confidence": 0.9}},
  "it_experience_years": {{"value": 3, "confidence": 0.7}},
  "education_level": {{"value": 1, "confidence": 0.8}},
  "has_leadership": {{"value": false, "confidence": 0.6}},
  "certifications_count": {{"value": 0, "confidence": 0.5}},
  "career_progression": {{"value": 3, "confidence": 0.6}},
  "company_count": {{"value": 2, "confidence": 0.8}},
  "project_complexity": {{"value": 3, "confidence": 0.5}}
}}

CV:
{cv_text}
"""


def _load_ml_artifacts() -> tuple:
    """Load the trained ML model and preprocessing artifacts."""
    model = joblib.load(_MODELS_DIR / "best_model.joblib")
    label_encoder = joblib.load(_MODELS_DIR / "label_encoder.joblib")

    with open(_MODELS_DIR / "feature_list.json", "r") as f:
        feature_names = json.load(f)

    return model, label_encoder, feature_names


def _load_job(job_id: str) -> Optional[dict]:
    """Load a specific job from the catalog."""
    with open(_DATA_DIR / "job_catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)

    for job in catalog["jobs"]:
        if job["job_id"] == job_id:
            return job
    return None


def _extract_cv_features(cv_text: str) -> dict:
    """Use Gemini to extract structured features from CV text."""
    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=_EXTRACTION_PROMPT.format(cv_text=cv_text),
    )

    response_text = response.text.strip()
    # Remove markdown code fences if present
    if response_text.startswith("```"):
        lines = response_text.split("\n")
        lines = [l for l in lines if not l.startswith("```")]
        response_text = "\n".join(lines)

    return json.loads(response_text)


def _normalize_skill(skill: str) -> str:
    """Normalize a skill name for matching."""
    return skill.lower().strip()


def _compute_features(cv_data: dict, job: dict) -> tuple[dict, dict]:
    """Compute the 13 ML features from extracted CV data and job info.

    Returns:
        tuple: (feature_dict, confidence_dict) where feature_dict has the 13
               feature values and confidence_dict has confidence per feature.
    """
    # Extract values and confidences
    skills_info = cv_data.get("skills", {"value": [], "confidence": 0.0})
    cv_skills = set(_normalize_skill(s) for s in skills_info.get("value", []))
    skills_conf = skills_info.get("confidence", 0.5)

    years_info = cv_data.get("it_experience_years", {"value": 0, "confidence": 0.5})
    cv_it_years = years_info.get("value", 0) or 0
    years_conf = years_info.get("confidence", 0.5)

    edu_info = cv_data.get("education_level", {"value": 1, "confidence": 0.5})
    cv_edu_level = edu_info.get("value", 1) or 1
    edu_conf = edu_info.get("confidence", 0.5)

    leadership_info = cv_data.get("has_leadership", {"value": False, "confidence": 0.5})
    has_leadership = int(leadership_info.get("value", False) or False)
    leadership_conf = leadership_info.get("confidence", 0.5)

    cert_info = cv_data.get("certifications_count", {"value": 0, "confidence": 0.5})
    certifications_count = cert_info.get("value", 0) or 0
    cert_conf = cert_info.get("confidence", 0.5)

    progression_info = cv_data.get("career_progression", {"value": 3, "confidence": 0.5})
    career_progression = progression_info.get("value", 3) or 3
    progression_conf = progression_info.get("confidence", 0.5)

    company_info = cv_data.get("company_count", {"value": 0, "confidence": 0.5})
    company_count = company_info.get("value", 0) or 0
    company_conf = company_info.get("confidence", 0.5)

    complexity_info = cv_data.get("project_complexity", {"value": 3, "confidence": 0.5})
    project_complexity = complexity_info.get("value", 3) or 3
    complexity_conf = complexity_info.get("confidence", 0.5)

    # Job requirements
    job_required = set(_normalize_skill(s) for s in job.get("core_skills", []))
    job_nice = set(_normalize_skill(s) for s in job.get("nice_to_have", []))

    # Map seniority
    seniority_map = {"junior": 1, "junior–mid": 2, "junior-mid": 2, "mid": 2, "senior": 3, "lead": 4}
    job_seniority = seniority_map.get(
        job.get("seniority_level", "Junior–Mid").lower(), 2
    )

    # For experience/education gaps, use reasonable defaults from job
    job_min_years = {"junior": 0, "junior–mid": 1, "junior-mid": 1, "mid": 3, "senior": 5, "lead": 7}
    job_years_req = job_min_years.get(
        job.get("seniority_level", "Junior–Mid").lower(), 1
    )
    job_edu_level = 1  # Default: bachelor level

    # Compute features
    required_matches = cv_skills & job_required
    skill_match_count = len(required_matches)
    skill_match_ratio = round(
        skill_match_count / len(job_required), 3
    ) if job_required else 0.0
    nice_skill_match = len(cv_skills & job_nice)

    experience_gap = round(cv_it_years - job_years_req, 1)
    experience_meets_req = int(cv_it_years >= job_years_req)
    education_gap = cv_edu_level - job_edu_level

    features = {
        "skill_match_ratio": skill_match_ratio,
        "skill_match_count": skill_match_count,
        "nice_skill_match": nice_skill_match,
        "cv_it_years": cv_it_years,
        "experience_gap": experience_gap,
        "experience_meets_req": experience_meets_req,
        "education_gap": education_gap,
        "has_leadership": has_leadership,
        "certifications_count": certifications_count,
        "career_progression": career_progression,
        "company_count": company_count,
        "project_complexity": project_complexity,
        "job_seniority": job_seniority,
    }

    confidences = {
        "skill_match_ratio": skills_conf,
        "skill_match_count": skills_conf,
        "nice_skill_match": skills_conf,
        "cv_it_years": years_conf,
        "experience_gap": years_conf,
        "experience_meets_req": years_conf,
        "education_gap": edu_conf,
        "has_leadership": leadership_conf,
        "certifications_count": cert_conf,
        "career_progression": progression_conf,
        "company_count": company_conf,
        "project_complexity": complexity_conf,
        "job_seniority": 1.0,  # comes from job catalog, always certain
    }

    return features, confidences


def _update_features_from_answers(
    features: dict, confidences: dict, answers: dict, job: dict
) -> tuple[dict, dict]:
    """Update features based on user answers to active questions.

    Accepts both raw extraction keys (e.g. "it_experience_years") and
    ML feature names (e.g. "cv_it_years") so the agent can use either.
    """
    updated = features.copy()
    updated_conf = confidences.copy()

    # Normalize: accept ML feature names as aliases for extraction keys
    if "cv_it_years" in answers and "it_experience_years" not in answers:
        answers["it_experience_years"] = answers["cv_it_years"]
    if "skill_match_ratio" in answers or "skill_match_count" in answers:
        # These are computed features; if agent sends them, map to skills
        pass  # No direct mapping possible, ignore gracefully

    if "skills" in answers:
        new_skills = set(_normalize_skill(s) for s in answers["skills"])
        job_required = set(_normalize_skill(s) for s in job.get("core_skills", []))
        job_nice = set(_normalize_skill(s) for s in job.get("nice_to_have", []))
        required_matches = new_skills & job_required
        updated["skill_match_count"] = len(required_matches)
        updated["skill_match_ratio"] = round(
            len(required_matches) / len(job_required), 3
        ) if job_required else 0.0
        updated["nice_skill_match"] = len(new_skills & job_nice)
        updated_conf["skill_match_ratio"] = 0.9
        updated_conf["skill_match_count"] = 0.9
        updated_conf["nice_skill_match"] = 0.9

    if "it_experience_years" in answers:
        years = float(answers["it_experience_years"])
        updated["cv_it_years"] = years
        job_min_years = {"junior": 0, "junior–mid": 1, "junior-mid": 1, "mid": 3, "senior": 5, "lead": 7}
        job_years_req = job_min_years.get(
            job.get("seniority_level", "Junior–Mid").lower(), 1
        )
        updated["experience_gap"] = round(years - job_years_req, 1)
        updated["experience_meets_req"] = int(years >= job_years_req)
        updated_conf["cv_it_years"] = 0.95
        updated_conf["experience_gap"] = 0.95
        updated_conf["experience_meets_req"] = 0.95

    if "education_level" in answers:
        edu_map = {
            "λύκειο": 0, "high school": 0,
            "πτυχίο": 1, "bachelor": 1, "προπτυχιακό": 1,
            "μεταπτυχιακό": 2, "master": 2,
            "διδακτορικό": 3, "phd": 3,
        }
        edu_str = str(answers["education_level"]).lower().strip()
        edu_val = edu_map.get(edu_str, None)
        if edu_val is None:
            try:
                edu_val = int(answers["education_level"])
            except (ValueError, TypeError):
                edu_val = 1
        updated["education_gap"] = edu_val - 1  # 1 = bachelor baseline
        updated_conf["education_gap"] = 0.95

    if "has_leadership" in answers:
        val = answers["has_leadership"]
        if isinstance(val, str):
            val = val.lower().strip() in ("ναι", "yes", "true", "1")
        updated["has_leadership"] = int(bool(val))
        updated_conf["has_leadership"] = 0.95

    if "certifications_count" in answers:
        try:
            updated["certifications_count"] = int(answers["certifications_count"])
        except (ValueError, TypeError):
            pass
        updated_conf["certifications_count"] = 0.95

    if "career_progression" in answers:
        try:
            updated["career_progression"] = int(answers["career_progression"])
        except (ValueError, TypeError):
            pass
        updated_conf["career_progression"] = 0.95

    if "company_count" in answers:
        try:
            updated["company_count"] = int(answers["company_count"])
        except (ValueError, TypeError):
            pass
        updated_conf["company_count"] = 0.95

    if "project_complexity" in answers:
        try:
            updated["project_complexity"] = int(answers["project_complexity"])
        except (ValueError, TypeError):
            pass
        updated_conf["project_complexity"] = 0.95

    return updated, updated_conf


def _predict(features: dict, feature_names: list, model, label_encoder) -> dict:
    """Run ML prediction and return results.

    Note: XGBoost was trained on unscaled features, so no scaling is needed.
    """
    feature_vector = np.array([[features[f] for f in feature_names]])

    prediction = model.predict(feature_vector)[0]
    probabilities = model.predict_proba(feature_vector)[0]
    predicted_label = str(label_encoder.inverse_transform([prediction])[0])

    prob_dict = {}
    for i, cls in enumerate(label_encoder.classes_):
        prob_dict[str(cls)] = round(float(probabilities[i]) * 100, 1)

    return {
        "predicted_class": predicted_label,
        "probabilities": prob_dict,
    }


def _generate_explanation(features: dict, prediction: dict) -> dict:
    """Generate human-readable explanation based on feature values and importance."""
    positive_factors = []
    negative_factors = []

    # Analyze each feature
    if features["skill_match_ratio"] >= 0.6:
        positive_factors.append(
            f"Good skill match ({features['skill_match_ratio']:.0%})"
        )
    elif features["skill_match_ratio"] < 0.3:
        negative_factors.append(
            f"Low skill match ({features['skill_match_ratio']:.0%})"
        )

    if features["experience_gap"] >= 1:
        positive_factors.append(
            f"Experience exceeds requirements (+{features['experience_gap']} years)"
        )
    elif features["experience_gap"] < 0:
        negative_factors.append(
            f"Less experience than required ({features['experience_gap']} years)"
        )

    if features["education_gap"] >= 1:
        positive_factors.append("Education above requirements")
    elif features["education_gap"] < 0:
        negative_factors.append("Education below requirements")

    if features["cv_it_years"] >= 3:
        positive_factors.append(f"Significant IT experience ({features['cv_it_years']} years)")

    if features["project_complexity"] >= 4:
        positive_factors.append("Experience with complex projects")

    if features["has_leadership"]:
        positive_factors.append("Leadership experience")

    if features["certifications_count"] >= 1:
        positive_factors.append(
            f"{features['certifications_count']} certification(s)"
        )

    if features["nice_skill_match"] >= 2:
        positive_factors.append("Additional nice-to-have skills")

    return {
        "positive_factors": positive_factors[:3],
        "negative_factors": negative_factors[:3],
    }


def _suggest_questions(
    features: dict, confidences: dict, job: dict
) -> list[dict]:
    """Suggest active questions based on confidence AND feature value.

    Three-pass approach:
    1. Value-aware pass: high-importance features with low/negative values
       are always questioned (regardless of confidence), because the
       candidate may have skills/experience not listed in their CV.
    2. Confidence pass: features below the confidence threshold.
    3. Fallback: if still fewer than _MIN_QUESTIONS, pick top features
       by importance that don't have perfect confidence (< 1.0).
    """
    candidates = []
    already_selected: set[str] = set()

    # --- Pass 1: Value-aware questioning ---
    # When a high-importance feature has a problematic value, always ask.
    # This handles the case where the LLM correctly extracts what's in
    # the CV, but the CV itself is incomplete.
    _VALUE_TRIGGERS = {
        "skill_match_ratio": lambda v: v < 0.5,      # low skill match
        "skill_match_count": lambda v: v < 2,         # fewer than 2 skills
        "cv_it_years": lambda v: v < 1,               # very low experience
        "experience_meets_req": lambda v: v == 0,      # doesn't meet requirements
    }
    for feature_name, trigger_fn in _VALUE_TRIGGERS.items():
        if (feature_name in _QUESTION_TEMPLATES
                and feature_name in features
                and trigger_fn(features[feature_name])):
            importance = _FEATURE_IMPORTANCE.get(feature_name, 0)
            conf = confidences.get(feature_name, 1.0)
            candidates.append({
                "feature": feature_name,
                "importance": importance,
                "confidence": conf,
                "priority_score": importance * 1.5,  # boost priority
                "trigger": "low_value",
            })
            already_selected.add(feature_name)

    # --- Pass 2: Low confidence questioning ---
    for feature_name, importance in _FEATURE_IMPORTANCE.items():
        conf = confidences.get(feature_name, 1.0)
        if (conf < _CONFIDENCE_THRESHOLD
                and feature_name in _QUESTION_TEMPLATES
                and feature_name not in already_selected):
            candidates.append({
                "feature": feature_name,
                "importance": importance,
                "confidence": conf,
                "priority_score": importance * (1 - conf),
                "trigger": "low_confidence",
            })
            already_selected.add(feature_name)

    # --- Pass 3: Fallback to ensure minimum questions ---
    if len(candidates) < _MIN_QUESTIONS:
        fallback_candidates = []
        for feature_name, importance in _FEATURE_IMPORTANCE.items():
            conf = confidences.get(feature_name, 1.0)
            if (feature_name not in already_selected
                    and conf < 1.0
                    and feature_name in _QUESTION_TEMPLATES):
                fallback_candidates.append({
                    "feature": feature_name,
                    "importance": importance,
                    "confidence": conf,
                    "priority_score": importance * (1 - conf),
                    "trigger": "fallback",
                })
        fallback_candidates.sort(key=lambda x: x["priority_score"], reverse=True)
        needed = _MIN_QUESTIONS - len(candidates)
        candidates.extend(fallback_candidates[:needed])

    # Sort by priority (high importance + low confidence first)
    candidates.sort(key=lambda x: x["priority_score"], reverse=True)
    candidates = candidates[:_MAX_QUESTIONS]

    questions = []
    for c in candidates:
        template = _QUESTION_TEMPLATES[c["feature"]]
        # Fill in job-specific placeholders
        question_text = template.format(
            required_skills=", ".join(job.get("core_skills", [])),
            nice_skills=", ".join(job.get("nice_to_have", [])),
        )
        trigger = c.get("trigger", "unknown")
        if trigger == "low_value":
            reason = f"Low value in important feature (importance {c['importance']:.1%})"
        else:
            reason = f"Confidence {c['confidence']:.0%} in feature with importance {c['importance']:.1%}"

        questions.append({
            "feature": c["feature"],
            "question": question_text,
            "reason": reason,
        })

    return questions


def run_screening_pipeline(cv_text: str, job_id: str, answers: Optional[str] = None) -> dict:
    """Evaluates how well a candidate matches a job position.

    Analyzes the candidate's CV, estimates suitability for the position,
    and returns internal evaluation results along with suggested questions
    for clarification.

    Call this tool twice:
    - First time: with cv_text and job_id (without answers) for initial evaluation.
    - Second time: with the same cv_text, job_id + answers (JSON string)
      after asking the candidate the suggested_questions.

    IMPORTANT: Results are INTERNAL. Do not reveal categories, scores,
    or probabilities to the candidate.

    Args:
        cv_text: The text of the candidate's CV.
        job_id: The job position ID (e.g., JOB_ML_01).
        answers: Optional JSON string with answers collected during
                 the conversation. Use the feature keys from the
                 suggested_questions. Format:
                 '{{"cv_it_years": 3, "skills": ["Python", "SQL"],
                   "education_level": "Master", "has_leadership": true}}'

    Returns:
        dict: Internal evaluation results with predicted_class,
              positive/negative factors, and suggested_questions.
    """
    logger.info("=" * 60)
    logger.info("SCREENING PIPELINE — START")
    logger.info("=" * 60)
    logger.info("INPUT | job_id: %s | cv_text length: %d chars | answers: %s",
                job_id, len(cv_text), "YES" if answers else "NO")

    # Load job
    job = _load_job(job_id)
    if not job:
        logger.error("Job '%s' not found.", job_id)
        return {"status": "error", "error_message": f"Job '{job_id}' not found."}
    logger.info("JOB LOADED | %s (%s)", job["title"], job["role_family"])

    # Load ML artifacts
    try:
        model, label_encoder, feature_names = _load_ml_artifacts()
    except Exception as e:
        logger.error("Failed to load ML model: %s", e)
        return {"status": "error", "error_message": f"Failed to load ML model: {e}"}
    logger.info("ML MODEL LOADED | %d features", len(feature_names))

    # Extract CV features
    try:
        logger.info("EXTRACTING CV features via LLM...")
        cv_data = _extract_cv_features(cv_text)
        logger.info("CV EXTRACTION RESULT:")
        for field, info in cv_data.items():
            val = info.get("value", "?")
            conf = info.get("confidence", "?")
            logger.info("  %-25s value=%-30s confidence=%.2f", field, str(val)[:30], conf if isinstance(conf, (int, float)) else 0)
    except Exception as e:
        logger.error("Failed to extract CV features: %s", e)
        return {"status": "error", "error_message": f"Failed to extract CV features: {e}"}

    # Compute ML features
    features, confidences = _compute_features(cv_data, job)
    logger.info("COMPUTED ML FEATURES (13):")
    for fname in feature_names:
        logger.info("  %-25s value=%-10s confidence=%.2f",
                     fname, features.get(fname, "?"), confidences.get(fname, 0))

    # Update with answers if provided (second run)
    is_second_run = False
    if answers:
        is_second_run = True
        logger.info("SECOND RUN — updating features with user answers")
        try:
            answers_dict = json.loads(answers) if isinstance(answers, str) else answers
            logger.info("USER ANSWERS: %s", json.dumps(answers_dict, ensure_ascii=False))
            features, confidences = _update_features_from_answers(
                features, confidences, answers_dict, job
            )
            logger.info("UPDATED FEATURES:")
            for fname in feature_names:
                logger.info("  %-25s value=%-10s confidence=%.2f",
                             fname, features.get(fname, "?"), confidences.get(fname, 0))
        except (json.JSONDecodeError, TypeError) as e:
            logger.error("Invalid answers format: %s", e)
            return {"status": "error", "error_message": f"Invalid answers format: {e}"}

    # Run prediction (no scaling — XGBoost was trained on raw features)
    prediction = _predict(features, feature_names, model, label_encoder)
    logger.info("PREDICTION | Class: %s | Probabilities: %s",
                prediction["predicted_class"], prediction["probabilities"])

    # Generate explanation
    explanation = _generate_explanation(features, prediction)
    logger.info("EXPLANATION | Positive: %s | Negative: %s",
                explanation["positive_factors"], explanation["negative_factors"])

    # Suggest questions (only on first run)
    suggested_questions = []
    if not is_second_run:
        suggested_questions = _suggest_questions(features, confidences, job)
        logger.info("SUGGESTED QUESTIONS (%d):", len(suggested_questions))
        for q in suggested_questions:
            logger.info("  [%s] %s", q["feature"], q["question"][:60])

    result = {
        "status": "success",
        "is_second_run": is_second_run,
        "job_title": job["title"],
        "predicted_class": prediction["predicted_class"],
        "probabilities": prediction["probabilities"],
        "positive_factors": explanation["positive_factors"],
        "negative_factors": explanation["negative_factors"],
        "feature_values": {k: round(v, 3) if isinstance(v, float) else v for k, v in features.items()},
        "confidence_scores": {k: round(v, 2) for k, v in confidences.items()},
    }

    if suggested_questions:
        result["suggested_questions"] = suggested_questions

    logger.info("OUTPUT | %s", json.dumps(result, ensure_ascii=False, indent=2))
    logger.info("=" * 60)
    logger.info("SCREENING PIPELINE — END")
    logger.info("=" * 60)

    return result
