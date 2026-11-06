# AI Model Selector & Cost Estimator

An intelligent model recommendation tool that evaluates local and cloud-based AI models based on task suitability, privacy requirements, hardware constraints, context window, and estimated monthly costs.

This project is part of my **AI Engineering Bootcamp**, exploring practical approaches to selecting AI models for real-world product requirements.

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Technologies & Concepts](#technologies--concepts)
- [How It Works](#how-it-works)
- [Scoring System](#scoring-system)
- [Getting Started](#getting-started)
- [Command-Line Arguments](#command-line-arguments)
- [Project Structure](#project-structure)
- [Output](#output)
- [Learning Objectives](#learning-objectives)
- [Potential Future Improvements](#potential-future-improvements)

## Project Overview

Choosing an AI model is not simply about selecting the largest or most powerful model. Different applications have different requirements regarding privacy, performance, hardware resources, context length, and operational costs.

This command-line application helps product teams make informed decisions by evaluating AI models across multiple criteria and generating an explainable ranking.

It supports four types of AI workloads:

- **Summarization**
- **Question Answering**
- **Content Generation**
- **Code Generation**

The application can also detect locally installed models through the [Ollama](https://ollama.com/) API.

## Features

- **Multi-criteria Model Evaluation:** Rank models based on task suitability, privacy, available RAM, and context window.
- **Monthly Cost Estimation:** Calculate estimated cloud API costs using input and output token pricing.
- **Privacy-aware Recommendations:** Give local models higher scores when privacy requirements are high.
- **Hardware Compatibility:** Penalize local models that exceed available system RAM.
- **Context Window Validation:** Identify models that cannot handle the required input and output tokens.
- **Ollama Integration:** Detect locally installed models through the local Ollama API.
- **Explainable Scoring:** Display positive reasons and limitations behind each recommendation.
- **Performance & Energy Considerations:** Include estimated latency and energy consumption in model scoring.
- **JSON Model Catalog:** Load and validate model specifications from an external JSON file.
- **Markdown Reporting:** Automatically generate a detailed report containing model rankings and evaluation results.

## Technologies & Concepts

- Python 3
- Dataclasses
- Object-oriented programming
- Command-line interfaces (`argparse`)
- JSON parsing and validation
- HTTP requests using `urllib`
- REST API integration
- Token-based cost estimation
- Model evaluation and ranking algorithms
- File handling and Markdown generation

The project uses only Python's standard library, so no external Python packages are required.

## How It Works

The application follows these main steps:

1. **Collect Requirements:** Receive the user's workload, privacy level, available RAM, monthly request volume, average input/output tokens, and budget.
2. **Load Model Catalog:** Read model specifications and pricing information from `models.json`.
3. **Calculate Token Usage:** Estimate monthly input and output token consumption.
4. **Estimate Costs:** Calculate cloud model costs based on input and output token pricing.
5. **Evaluate Models:** Apply scoring adjustments based on task suitability, privacy, RAM, context window, budget, latency, and energy consumption.
6. **Check Ollama (Optional):** Detect locally installed models when Ollama integration is enabled.
7. **Rank Recommendations:** Sort models by their final scores and estimated costs.
8. **Generate Reports:** Display the top three recommendations and export a detailed Markdown report.

## Scoring System

Each model starts with a base score of **50 points**. Additional points or penalties are applied according to the evaluation criteria.

| Evaluation Criteria | Scoring Logic |
|---|---|
| Task suitability | Based on task-specific scores |
| Privacy | Favors local models for high-privacy workloads |
| RAM compatibility | Penalizes models exceeding available RAM |
| Context window | Penalizes insufficient context capacity |
| Monthly budget | Rewards models within budget |
| Latency | Penalizes higher estimated response times |
| Energy consumption | Penalizes higher estimated energy usage |
| Missing metrics | Applies a configurable uncertainty penalty |
| Ollama availability | Rewards installed local models |

The final ranking is designed to be explainable: every recommendation includes its positive factors and limitations.

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Git
- Optional: [Ollama](https://ollama.com/) for local model detection

### Installation

Clone the repository:

```bash
git clone https://github.com/MHAltafi/AI-Engineering-Bootcamp.git
```

Navigate to the project directory:

```bash
cd AI-Engineering-Bootcamp/01-AI-Model-Selector
```

Ensure that `models.json` is available in the project directory alongside `AIModelSelector.py`.

### Running the Application

Run with default sample inputs:

```bash
python AIModelSelector.py
```

Evaluate models for a coding workload with high privacy requirements:

```bash
python AIModelSelector.py --task coding --privacy high --ram 16 --requests 5000
```

Evaluate a question-answering workload with custom token requirements:

```bash
python AIModelSelector.py --task qa --input-tokens 1800 --output-tokens 350
```

Check locally installed Ollama models:

```bash
python AIModelSelector.py --check-ollama
```

Customize the monthly budget:

```bash
python AIModelSelector.py --task content --budget 100 --requests 10000
```

## Command-Line Arguments

| Argument | Description | Default |
|---|---|---|
| `--task` | Workload type: summary, qa, content, coding | summary |
| `--privacy` | Privacy requirement: low, medium, high | medium |
| `--ram` | Available system RAM (GB) | 16 |
| `--requests` | Monthly request volume | 1000 |
| `--input-tokens` | Average input tokens per request | 1200 |
| `--output-tokens` | Average output tokens per request | 300 |
| `--budget` | Monthly budget in USD | 50 |
| `--check-ollama` | Check locally installed Ollama models | Disabled |
| `--catalog` | Custom model catalog JSON path | models.json |
| `--report` | Markdown report output path | model_report.md |

Additional scoring parameters are available for latency, energy consumption, and missing metric penalties. Run `python solution.py --help` to see all options.

## Project Structure

```text
.
├── AIModelSelector.py       # Main application
├── models.json       # Model specifications and pricing
├── model_report.md   # Generated evaluation report
└── README.md         # Project documentation
```

## Output

The application generates:

- Total monthly input and output token consumption.
- Estimated monthly costs for each model.
- A ranked list of AI models.
- The top three recommendations.
- Positive evaluation factors and identified limitations.
- A detailed Markdown report (`model_report.md`).

**Note:** Model prices, task scores, latency, energy consumption, and hardware requirements are illustrative sample estimates and should be updated with reliable model-specific information. Local inference costs exclude hardware and electricity expenses.

## Learning Objectives

Through this project, I explored:

- Understanding the differences between local and cloud-based AI inference.
- Learning token economics, context windows, and API pricing.
- Translating business requirements into technical evaluation criteria.
- Designing explainable model-selection and ranking algorithms.
- Using Python dataclasses for structured data management.
- Building command-line applications with `argparse`.
- Integrating local REST APIs using Python's standard library.
- Validating external JSON configurations.
- Generating automated Markdown reports.

## Potential Future Improvements

- Integrate live pricing information from model providers.
- Add real-world benchmarking for latency and inference performance.
- Improve hardware compatibility estimation.
- Introduce additional evaluation criteria such as accuracy and reliability.
- Support more local inference engines.
- Build a web-based interface for interactive model comparisons.

---

**Part of my AI Engineering Bootcamp projects.**