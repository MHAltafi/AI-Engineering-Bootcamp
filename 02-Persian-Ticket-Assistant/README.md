# Persian Support Ticket Classification & Prioritization

A Python-based project for classifying and prioritizing Persian customer support tickets through text preprocessing, rule-based classification, generative LLMs, and SystemOne decision models.

The project explores different approaches to automated ticket processing and compares their predictions to understand how traditional rules, generative AI, and decision-oriented models handle the same task.

## Table of Contents

- [Project Workflow](#project-workflow)
  - [1. Persian Text Preprocessing](#1-persian-text-preprocessing)
  - [2. Rule-Based Baseline](#2-rule-based-baseline)
  - [3. Generative LLMs with Ollama](#3-generative-llms-with-ollama)
  - [4. SystemOne Decision Models](#4-systemone-decision-models)
  - [5. Model Comparison](#5-model-comparison)
  - [6. Streamlit Interface](#6-streamlit-interface)
- [Technologies](#technologies)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Learning Objectives](#learning-objectives)
- [Potential Future Improvements](#potential-future-improvements)

## Project Workflow

### 1. Persian Text Preprocessing

The first step is preparing Persian ticket text for consistent processing.

The preprocessing function normalizes Arabic and Persian character variations, removes tatweel characters, handles zero-width non-joiners, and cleans up whitespace.

This helps reduce inconsistencies in Persian text and improves the reliability of subsequent classification approaches.

### 2. Rule-Based Baseline

A rule-based classifier provides a transparent baseline for evaluating AI-based approaches.

It uses weighted Persian keywords and predefined rules to classify tickets into four categories:

- Billing
- Technical
- Account
- General

The baseline also assigns an urgency level (High, Medium, or Low), calculates category scores, identifies matched rules, generates a short summary, and recommends an appropriate support action.

Its results provide a reference point for comparing the predictions of generative and decision models.

### 3. Generative LLMs with Ollama

The next approach uses locally hosted generative language models through the Ollama Chat API.

Instead of relying only on predefined keywords, an LLM processes ticket text and generates classification and urgency predictions.

The integration supports configurable model selection and allows the results to be compared with the rule-based baseline.

Default model: `gemma3:4b`

### 4. SystemOne Decision Models

**SystemOne introduces a separate decision-model approach to the project.**

Using a dedicated SystemOne integration, the application evaluates ticket classification and prioritization through decision-oriented models.

Unlike the generative LLM integration, this is treated as a separate decision-model workflow, allowing its outputs to be examined independently.

Features include:

- Configurable decision-model selection.
- Ticket category and urgency predictions.
- Category and urgency confidence scores.
- Category and urgency probability values.
- Comparison with the rule-based baseline.
- Comparison with generative LLM outputs.

Default decision model: `kev:4b-q4_K_M`

The two integrations use separate endpoints:

```python
OLLAMA_URL = "http://localhost:11434/api/chat"
SYSTEMONE_URL = "http://localhost:11434/v1/systemone"
```

### 5. Model Comparison

The project brings together the three approaches to examine how they handle the same support tickets.

| Approach | Processing Method |
|---|---|
| Rule-Based Baseline | Weighted keywords and predefined rules |
| Generative LLM | Ollama Chat API |
| SystemOne | Ollama model through the SystemOne API (/v1/systemone) |

The application compares predictions based on:

- **Category agreement:** Whether approaches assign the same ticket category.
- **Urgency agreement:** Whether approaches assign the same urgency level.

This makes it possible to identify where the approaches agree or produce different decisions.

The comparisons measure agreement, not necessarily correctness. A manually labeled dataset would be needed for rigorous accuracy evaluation.

### 6. Streamlit Interface

A Streamlit application provides an interactive interface for using and exploring the system.

It includes three main sections:

- **Single Ticket Analysis:** Submit a Persian ticket and inspect its classification and predictions.
- **JSONL File Processing:** Upload multiple tickets, process them, compare model outputs, and download CSV reports.
- **Operator Corrections & Learning:** Correct classification results and generate learned keywords from operator feedback.

The interface also supports enabling Ollama and SystemOne comparisons.

## Technologies

- Python
- Ollama API
- SystemOne decision models
- Streamlit
- JSONL and CSV
- Python standard library
- Regular expressions

## Project Structure

```text
02-Persian-Ticket-Assistant/
│
├── PersianTicketAssistant.py
├── streamlit.py
├── tickets.jsonl
├── corrections.jsonl
├── learned_keywords.json
└── report.csv
```

Generated files include operator corrections, learned keywords, and classification reports.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/MHAltafi/AI-Engineering-Bootcamp.git
cd AI-Engineering-Bootcamp/02-Persian-Ticket-Assistant
```

Install Streamlit (required only for the web interface):

```bash
pip install streamlit
```

The rule-based command-line implementation uses Python's standard library. Ollama and SystemOne integrations require their respective local services to be available.

### Run the Rule-Based Baseline

```bash
python PersianTicketAssistant.py --input tickets.jsonl
```

### Run with Generative LLMs

```bash
python PersianTicketAssistant.py --input tickets.jsonl --ollama
```

### Run with SystemOne Decision Models

```bash
python PersianTicketAssistant.py --input tickets.jsonl --decision
```

### Compare Both Model Approaches

```bash
python PersianTicketAssistant.py --input tickets.jsonl --ollama --decision
```

### Classify a Single Ticket

You can classify an individual Persian support ticket directly from the command line:

```bash
python PersianTicketAssistant.py --text "رمز عبورم کار نمی‌کند و حسابم قفل شده"
```

### Learning from Operator Corrections

The assistant supports learning from operator feedback. When a ticket is incorrectly classified, submit its text and the correct category:

```bash
python PersianTicketAssistant.py --correct-text "وضعیت اشتراک من نامشخص است" --correct-category account

python PersianTicketAssistant.py --correct-text "وضعیت اشتراک هنوز تغییر نکرده" --correct-category account
```

Corrections are appended to `corrections.jsonl`. After collecting feedback, generate learned keywords:

```bash
python PersianTicketAssistant.py --learn
```

The learning process extracts recurring words and two- or three-word phrases from corrected tickets. Phrases appearing at least twice are added to `learned_keywords.json`.

The classifier automatically loads this file during subsequent classifications, extending the original rule-based keyword set.

### Launch Streamlit

```bash
streamlit run streamlit.py
```

*Note: Renaming `streamlit.py` to `app.py` is recommended to avoid potential conflicts with the installed Streamlit package.*

---
## Learning Objectives

Through this project, I explored:

- Understanding Persian text normalization and preprocessing challenges.
- Designing rule-based text classification using weighted keywords and predefined rules.
- Implementing ticket categorization and urgency prioritization.
- Integrating locally hosted generative LLMs through the Ollama Chat API.
- Working with the SystemOne decision-model API.
- Comparing rule-based, generative, and decision-model approaches.
- Evaluating model agreement and understanding the difference between agreement and accuracy.
- Processing structured ticket data using JSONL files.
- Building command-line applications with Python's `argparse`.
- Developing interactive applications with Streamlit.
- Implementing operator feedback and keyword-based learning.
- Exporting classification results and reports to CSV.

## Potential Future Improvements

- Build a manually labeled Persian ticket dataset for more reliable model evaluation.
- Introduce quantitative metrics such as precision, recall, and F1-score.
- Improve Persian language preprocessing and semantic understanding.
- Expand the rule-based classifier with more categories and keywords.
- Explore additional local language models and decision-model configurations.
- Improve the learning mechanism using a larger collection of operator corrections.
- Add confidence calibration and evaluate prediction reliability.
- Support batch processing of larger ticket datasets.
- Add visual analytics for category distribution and urgency trends.
- Introduce model performance comparisons, including latency and resource usage.

---

**Part of my AI Engineering Bootcamp projects.**