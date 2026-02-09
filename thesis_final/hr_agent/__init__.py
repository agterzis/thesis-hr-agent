import logging
import sys

# ANSI color codes for terminal output
_CYAN = "\033[36m"
_YELLOW = "\033[33;1m"
_GREEN = "\033[32m"
_RED = "\033[31m"
_MAGENTA = "\033[35m"
_RESET = "\033[0m"


class _ColorFormatter(logging.Formatter):
    """Custom formatter that applies ANSI colors based on log message content."""

    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        timestamp = self.formatTime(record, self.datefmt)
        prefix = f"{timestamp} [{record.name}] "

        # Separators / borders
        if msg.startswith("=") or msg.startswith("-"):
            return f"{_MAGENTA}{prefix}{msg}{_RESET}"

        # Tool name headers
        if "TOOL:" in msg or "PIPELINE" in msg:
            return f"{_CYAN}{prefix}{msg}{_RESET}"

        # Input/Output labels
        if msg.startswith("INPUT") or msg.startswith("OUTPUT"):
            return f"{_CYAN}{prefix}{msg}{_RESET}"

        # ML prediction results
        if "PREDICTION" in msg or "Class:" in msg or "Probabilities:" in msg:
            return f"{_YELLOW}{prefix}{msg}{_RESET}"

        # Feature values
        if "FEATURE" in msg or msg.startswith("  "):
            return f"{_GREEN}{prefix}{msg}{_RESET}"

        # Errors
        if record.levelno >= logging.ERROR:
            return f"{_RED}{prefix}{msg}{_RESET}"

        # Extraction results
        if "EXTRACTION" in msg or "EXPLANATION" in msg:
            return f"{_GREEN}{prefix}{msg}{_RESET}"

        # Suggested questions
        if "QUESTION" in msg:
            return f"{_YELLOW}{prefix}{msg}{_RESET}"

        # Job/model loaded
        if "LOADED" in msg:
            return f"{_GREEN}{prefix}{msg}{_RESET}"

        # Second run / answers
        if "SECOND RUN" in msg or "USER ANSWERS" in msg or "UPDATED" in msg:
            return f"{_YELLOW}{prefix}{msg}{_RESET}"

        # Default
        return f"{prefix}{msg}"


# Configure logging so tool logs are visible in the terminal with colors
_handler = logging.StreamHandler(sys.stderr)
_handler.setFormatter(_ColorFormatter(datefmt="%H:%M:%S"))
logging.getLogger("hr_agent.tools").setLevel(logging.INFO)
logging.getLogger("hr_agent.tools").addHandler(_handler)

from . import agent
