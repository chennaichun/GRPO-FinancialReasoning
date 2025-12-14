# GRPO Financial Data

A reproducible project for **financial reasoning** data preparation and **SFT + GRPO** training (Unsloth / TRL-style), with optional evaluation via **LLM-as-a-Judge**.  
Designed to be **GitHub-friendly**: raw datasets, large model artifacts, and secrets are kept **out of version control** by default.

---

## Features

- ✅ Data preparation utilities for finance QA / reasoning datasets (e.g., FinQA-style)
- ✅ Training workflows:
  - Supervised Fine-Tuning (SFT)
  - GRPO fine-tuning (policy optimization for reasoning quality)
- ✅ Evaluation:
  - structured output checks / basic metrics
  - optional LLM-as-a-Judge scoring (OpenAI-compatible endpoints)
- ✅ Clean repo hygiene:
  - `.env` for keys (ignored)
  - `data/raw/` for large files (ignored)
  - small `data/sample/` committed for tests and examples
