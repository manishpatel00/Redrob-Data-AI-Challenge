# Intelligent Candidate Discovery & Ranking — Redrob Data & AI Challenge

## Overview

This repository contains a production-grade, CPU-only candidate ranking engine for the Redrob Intelligent Candidate Discovery & Ranking Challenge. Given a 100,000-candidate pool and a specific Job Description (Senior AI Engineer at Redrob AI), the system identifies and ranks the **top 100 best-fit candidates** using a multi-dimensional heuristic scoring architecture.

**Runtime:** ~90 seconds on CPU | **Memory:** <1GB | **Dependencies:** Pure Python 3 stdlib (zero pip installs)

---

## Architecture

The ranking engine uses **6 independent sub-scorers** combined via weighted sum, designed to avoid the known traps in the dataset (keyword stuffers, honeypots, consulting-only backgrounds):

```
┌─────────────────────────────────────────────────────-┐
│                  GATE FILTERS                        │
│  1. Honeypot Detection (impossible profiles)         │
│  2. Keyword-Stuffer Trap (non-tech title + AI skills)│
│  3. Zero Technical Fit (no relevant signals)         │
└──────────────────────┬──────────────────────────────-┘
                       ▼
┌───────────────────────────────────────────────────--──┐
│              6-DIMENSIONAL SCORING                    │
│                                                       │
│  Technical Fit (40%)  │ Career Trajectory (25%)       │
│  • 3-tier skill match │ • Product vs consulting cos   │
│  • Description NLP    │ • Title progression           │
│  • Production signals │ • Role-type classification    │
│                       │                               │
│  Experience (15%)     │ Behavioral Signals (12%)      │
│  • 5-9yr sweet spot   │ • Platform recency            │
│  • Graduated falloff  │ • Response rate               │
│                       │ • GitHub activity             │
│                       │                               │
│  Logistics (8%)       │                               │
│  • Location matching  │                               │
│  • Notice period      │                               │
│  • Work mode          │                               │
└────────────────────────────────────────────────────--─┘
```

### Key Design Decisions

1. **Description > Keywords**: The JD explicitly warns that keyword matching is a trap. Our technical scorer weights career description analysis (50%) higher than skill-list matching (40%), analyzing for production deployment signals, retrieval/ranking domain signals, and ML engineering signals.

2. **Honeypot Detection**: Multi-heuristic system checking for impossible expert claims (10+ expert skills with 0 duration), impossible job timelines, and contradictory assessment scores.

3. **Keyword-Stuffer Trap Detection**: Identifies candidates with non-technical titles (Marketing Manager, HR Manager, etc.) who have suspiciously many ML/AI skills listed — a known trap in the dataset.

4. **Career Trajectory Analysis**: Distinguishes product company experience (strong positive) from consulting-only careers (JD disqualifier). Detects title-chasing patterns.

5. **Behavioral Signal Integration**: Platform engagement signals (last active date, recruiter response rate, open-to-work flag) serve as availability multipliers — a perfect-on-paper candidate inactive for 6+ months is down-weighted per JD guidance.

6. **Honest, Varied Reasoning**: Each candidate gets specific, fact-referenced reasoning that connects to JD requirements and acknowledges gaps. No templated responses.

---

## Quick Start

### Prerequisites
- Python 3.8+ (no pip installs required)

### Generate Submission

```bash
# Rank the full 100K candidate pool (takes ~26 seconds)
python rank.py candidates.jsonl team_antigravity.csv

# Validate the output
python validate_submission.py team_antigravity.csv
```

### Project Structure

```
├── rank.py                           # Main ranking engine (~1000 lines)
├── team_antigravity.csv              # Generated top-100 ranking (CSV)
├── team_antigravity.xlsx             # Generated top-100 ranking (Excel)
├── submission_metadata.yaml          # Filled metadata for portal
├── validate_submission.py            # Official format validator
├── candidates.jsonl                  # 100K candidate dataset (not in repo)
├── candidate_schema.json             # Schema reference
├── deep_eda.py                       # EDA script used during development
├── inspect_candidate.py              # Candidate inspection utility
└── README.md                         # This file
```

---

## Methodology Details

### Scoring Weights

| Dimension | Weight | Rationale |
|-----------|--------|-----------|
| Technical Fit | 40% | Core signal — does the candidate have retrieval/ranking/ML production experience? |
| Career Trajectory | 25% | JD-driven — product company background, consulting penalty, role progression |
| Experience Level | 15% | JD specifies 5-9 years with graduated falloff |
| Behavioral Signals | 12% | Availability/engagement — inactive candidates can't be hired |
| Logistics | 8% | Location, notice period, work mode — tiebreakers |

### Skill Taxonomy (3 Tiers)

- **Tier 1 (Must-Have):** embeddings, sentence-transformers, vector databases (Pinecone, Weaviate, Qdrant, Milvus, FAISS), hybrid search, BM25, learning-to-rank, NDCG, Python
- **Tier 2 (Nice-to-Have):** LoRA, QLoRA, PEFT, fine-tuning, RAG, XGBoost, Haystack, MLflow, MLOps
- **Tier 3 (Domain):** NLP, recommendation systems, ranking, retrieval, PyTorch, transformers, collaborative filtering
- **Anti-Signals:** Computer vision, speech, robotics (wrong domain per JD)

### Trap Detection

| Trap Type | Detection Method | Count |
|-----------|-----------------|-------|
| Honeypots | Multi-heuristic (expert+0months, impossible timelines, contradictory assessments) | ~1,120 rejected |
| Keyword Stuffers | Non-tech title + ≥5 ML skills, or no ML signals in career descriptions | ~6,170 rejected |
| No Technical Fit | Zero relevant skill or description signals | ~14,550 filtered |

---

## Compute Compliance

| Constraint | Limit | Actual |
|-----------|-------|--------|
| Runtime | ≤ 5 minutes | ~90 seconds |
| Memory | ≤ 16 GB | < 1 GB |
| Compute | CPU only | Pure Python, no GPU |
| Network | Offline | Zero API calls |
| Disk | ≤ 5 GB | < 500 MB |

---

## Author

**Manish Kumar**  
manishpatel953249@gmail.com
