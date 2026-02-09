"""HR Screening Agent — Main ADK agent definition."""

from google.adk.agents import Agent

from .prompts import SYSTEM_PROMPT
from .tools import get_job_catalog, answer_faq, run_screening_pipeline

root_agent = Agent(
    name="hr_screening_agent",
    model="gemini-2.0-flash",
    description="HR assistant that evaluates job candidates using machine learning "
                "and active dialogue to gather missing information.",
    instruction=SYSTEM_PROMPT,
    tools=[get_job_catalog, run_screening_pipeline, answer_faq],
)
