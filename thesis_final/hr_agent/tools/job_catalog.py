"""Tool: Get available job positions from the company catalog."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def get_job_catalog() -> dict:
    """Επιστρέφει τις διαθέσιμες θέσεις εργασίας της εταιρείας.

    Χρησιμοποίησε αυτό το εργαλείο όταν ο χρήστης θέλει να δει τις θέσεις
    ή να κάνει αίτηση. Επιστρέφει λίστα θέσεων με τίτλο, περιγραφή και
    απαιτούμενες δεξιότητες.

    Returns:
        dict: Λίστα θέσεων εργασίας με πληροφορίες.
    """
    logger.info("=" * 40)
    logger.info("TOOL: get_job_catalog — CALLED")
    logger.info("=" * 40)

    catalog_path = _DATA_DIR / "job_catalog.json"
    try:
        with open(catalog_path, "r", encoding="utf-8") as f:
            catalog = json.load(f)

        jobs_summary = []
        for job in catalog["jobs"]:
            jobs_summary.append({
                "job_id": job["job_id"],
                "title": job["title"],
                "role_family": job["role_family"],
                "description": job["description"],
                "core_skills": job["core_skills"],
                "nice_to_have": job.get("nice_to_have", []),
            })

        logger.info("OUTPUT | %d jobs found:", len(jobs_summary))
        for j in jobs_summary:
            logger.info("  [%s] %s", j["job_id"], j["title"])
        logger.info("=" * 40)

        return {
            "status": "success",
            "jobs": jobs_summary,
            "total": len(jobs_summary),
        }
    except FileNotFoundError:
        logger.error("Job catalog file not found: %s", catalog_path)
        return {"status": "error", "error_message": "Job catalog file not found."}
