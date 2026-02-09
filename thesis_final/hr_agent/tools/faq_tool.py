"""Tool: Answer company FAQs from the company_faq.md file."""

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

# Keywords mapped to FAQ section headers for simple matching
_FAQ_KEYWORDS = {
    "remote": "Είναι η εργασία remote ή on-site",
    "on-site": "Είναι η εργασία remote ή on-site",
    "υβριδ": "Είναι η εργασία remote ή on-site",
    "ωράριο": "Ποιο είναι το ωράριο εργασίας",
    "ώρες": "Ποιο είναι το ωράριο εργασίας",
    "μισθ": "Ποια είναι η μισθολογική πολιτική",
    "αποδοχ": "Ποια είναι η μισθολογική πολιτική",
    "λεφτά": "Ποια είναι η μισθολογική πολιτική",
    "χρήματα": "Ποια είναι η μισθολογική πολιτική",
    "διαδικασία": "Ποια είναι η διαδικασία πρόσληψης",
    "πρόσληψη": "Ποια είναι η διαδικασία πρόσληψης",
    "συνέντευξη": "Ποια είναι η διαδικασία πρόσληψης",
    "πτυχίο": "Απαιτείται πτυχίο για όλες τις θέσεις",
    "σπουδ": "Απαιτείται πτυχίο για όλες τις θέσεις",
    "onboarding": "Υπάρχει onboarding για νέους εργαζόμενους",
    "ένταξη": "Υπάρχει onboarding για νέους εργαζόμενους",
    "εκπαίδευση": "Υπάρχουν ευκαιρίες εκπαίδευσης και εξέλιξης",
    "εξέλιξη": "Υπάρχουν ευκαιρίες εκπαίδευσης και εξέλιξης",
    "μάθηση": "Υπάρχουν ευκαιρίες εκπαίδευσης και εξέλιξης",
    "δεδομένα": "Πώς χρησιμοποιούνται τα δεδομένα των υποψηφίων",
    "προσωπικ": "Πώς χρησιμοποιούνται τα δεδομένα των υποψηφίων",
    "privacy": "Πώς χρησιμοποιούνται τα δεδομένα των υποψηφίων",
    "feedback": "Μπορώ να λάβω feedback αν δεν προχωρήσω",
    "ανατροφοδότηση": "Μπορώ να λάβω feedback αν δεν προχωρήσω",
    "ερωτήσ": "Μπορώ να κάνω ερωτήσεις κατά τη διάρκεια της διαδικασίας",
}


def _load_faq() -> dict[str, str]:
    """Parse company_faq.md into a dict of {header: answer}."""
    faq_path = _DATA_DIR / "company_faq.md"
    text = faq_path.read_text(encoding="utf-8")

    sections: dict[str, str] = {}
    current_header = None
    current_body: list[str] = []

    for line in text.splitlines():
        if line.startswith("## "):
            if current_header:
                sections[current_header] = "\n".join(current_body).strip()
            current_header = line.lstrip("# ").strip()
            current_body = []
        elif current_header:
            current_body.append(line)

    if current_header:
        sections[current_header] = "\n".join(current_body).strip()

    return sections


def answer_faq(question: str) -> dict:
    """Απαντά σε ερωτήσεις σχετικά με την εταιρεία (FAQs).

    Χρησιμοποίησε αυτό το εργαλείο όταν ο χρήστης ρωτά κάτι σχετικά με
    την εταιρεία, τη διαδικασία πρόσληψης, τα δεδομένα, το ωράριο,
    τη μισθολογική πολιτική κ.λπ.

    Args:
        question: Η ερώτηση του χρήστη στα ελληνικά.

    Returns:
        dict: Η απάντηση ή μήνυμα ότι δεν βρέθηκε σχετική πληροφορία.
    """
    logger.info("=" * 40)
    logger.info("TOOL: answer_faq — CALLED")
    logger.info("INPUT | question: %s", question)
    logger.info("=" * 40)

    try:
        faqs = _load_faq()
    except FileNotFoundError:
        return {"status": "error", "error_message": "FAQ file not found."}

    question_lower = question.lower()

    # Try keyword matching
    for keyword, header_match in _FAQ_KEYWORDS.items():
        if keyword in question_lower:
            for header, answer in faqs.items():
                if header_match in header:
                    logger.info("OUTPUT | matched: '%s' (keyword: '%s')", header, keyword)
                    logger.info("OUTPUT | answer: %s", answer[:100])
                    return {
                        "status": "success",
                        "question_matched": header,
                        "answer": answer,
                    }

    # Fallback: search all FAQ headers for any word overlap
    question_words = set(re.findall(r"\w+", question_lower))
    best_match = None
    best_score = 0
    for header, answer in faqs.items():
        header_words = set(re.findall(r"\w+", header.lower()))
        overlap = len(question_words & header_words)
        if overlap > best_score:
            best_score = overlap
            best_match = (header, answer)

    if best_match and best_score >= 1:
        logger.info("OUTPUT | matched (fallback): '%s' (score: %d)", best_match[0], best_score)
        logger.info("OUTPUT | answer: %s", best_match[1][:100])
        return {
            "status": "success",
            "question_matched": best_match[0],
            "answer": best_match[1],
        }

    return {
        "status": "not_found",
        "message": "Δεν βρέθηκε σχετική πληροφορία στις συχνές ερωτήσεις. "
                   "Μπορείτε να ρωτήσετε σε επόμενο στάδιο της διαδικασίας.",
        "available_topics": list(faqs.keys()),
    }
