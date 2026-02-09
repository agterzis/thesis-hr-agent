# HR Candidate Screening with ML and LLM Agents

**Master's Thesis** - Aristotle University of Thessaloniki
Department of Informatics

## Overview

This project implements an intelligent HR screening agent that combines:

- **Machine Learning** (XGBoost classifier) for candidate evaluation
- **Large Language Models** for CV parsing and natural dialogue
- **Active Questioning** mechanism to gather missing information through conversation

The system evaluates candidates for tech positions (ML Engineer, Backend Developer, etc.) and provides personalized feedback.

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Candidate     │────▶│    LLM Agent     │────▶│    ML Model     │
│   (Chat UI)     │◀────│  (Google ADK)    │◀────│   (XGBoost)     │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                               │
                    ┌──────────┴──────────┐
                    ▼          ▼          ▼
              Job Catalog  Screening   FAQ Tool
                 Tool      Pipeline
```

## Key Features

- **Value-aware Questioning**: Asks questions based on feature values, not just extraction confidence
- **Two-pass Evaluation**: Baseline assessment → Active questions → Re-evaluation
- **Natural Feedback**: Converts ML predictions to human-friendly responses

## Project Structure

```
thesis_final/
├── hr_agent/              # Main agent implementation
│   ├── agent.py           # Agent definition
│   ├── prompts.py         # System prompt
│   └── tools/             # Agent tools
│       ├── screening_pipeline.py
│       ├── job_catalog.py
│       └── faq_tool.py
│
├── notebooks/          # ML pipeline (Jupyter)
│   ├── 01_Data_Cleaning.ipynb
│   ├── 02_LLM_Extraction.ipynb
│   ├── 03_Pairing_Labeling.ipynb
│   ├── 04_Feature_Engineering.ipynb
│   └── 05_Model_Training.ipynb
│
├── models/                # Trained model artifacts
├── data/                  # Datasets and processed features
└── images/                # Visualizations for thesis
```

## Installation

```bash
pip install -r requirements.txt
```

## Running the Agent

```bash
cd thesis_final
adk web hr_agent
```

Then open http://localhost:8000 in your browser.

## Environment Variables

Create a `.env` file in `hr_agent/`:

```
GOOGLE_API_KEY=your_api_key_here
```

## Model Performance

| Metric   | Score                            |
| -------- | -------------------------------- |
| Accuracy | 85.2%                            |
| Macro F1 | 0.84                             |
| Classes  | A (Strong), B (Partial), C (Low) |

## License

This project is part of academic research. Contact the author for usage permissions.
