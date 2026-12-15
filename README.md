# hackerrank-orchestrate-2026
AI-assisted marketing campaign analysis and budget recommendations using Python.
# HackerRank Orchestrate December 2026

### Marketing Campaign Analysis & Budget Recommendation System

A Python-based project developed for the **HackerRank Orchestrate December 2026 AI Agent Hackathon**.

## About the Project

The project helps analyze marketing campaign data and suggest how advertising budgets should be distributed.

It checks campaign performance, considers budget limits, and recommends which advertising options should receive funding.

## Main Features

- Analyzes marketing campaign performance.
- Suggests budget allocation decisions.
- Checks performance metrics and campaign restrictions.
- Uses available evidence to support recommendations.
- Generates results in CSV format.
- Includes an evaluation system to check the results.

## How It Works

1. Reads marketing campaign data.
2. Checks campaign results and restrictions.
3. Uses a rule-based planner to make budget decisions.
4. Generates recommendations and supporting explanations.
5. Evaluates the results.

## Technologies Used

- Python
- CSV and SQLite data
- Rule-based decision-making
- AI-assisted development tools

## AI Integration

The project includes code for optional Qwen vision-model integration using Ollama.

However, the model download could not be completed during the hackathon. The submitted version therefore used a **rule-based fallback without running the vision model**.

## Hackathon Results

**Event:** HackerRank Orchestrate December 2026

**Final Rank:** 1,431 out of 4,448 participants

**Overall Score:** 61.7/100

**Placement:** Top 32.2% approximately

## Running the Project

The project requires Python 3.10 or later and the hackathon dataset.

With the original dataset available in a sibling `dataset` folder, run the rule-based version from the parent directory:

```bash
python code/main.py --no-model --requests scored --output output.csv
```

The original hackathon dataset is not included in this repository.

## What I Learned

This hackathon helped me gain practical experience in building a Python-based decision-support system, working with campaign data, testing results, and developing a project under time constraints.

It also helped me understand how AI agents can combine data, rules, and tools to support decision-making.

## Project Note

This repository contains my hackathon project code. The submitted version used rule-based analysis, while the optional vision-model integration remains unverified.
