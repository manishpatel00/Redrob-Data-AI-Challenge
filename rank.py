#!/usr/bin/env python3
"""
rank_v2.py — Advanced Intelligent Candidate Ranking Engine
==========================================================
Hackathon: Redrob Intelligent Candidate Discovery & Ranking Challenge

Architecture: Multi-dimensional scoring with 6 independent sub-scorers
that each produce a 0-1 normalized score, combined via weighted sum.

Design philosophy (from the JD itself):
  "The right answer is not 'find candidates whose skills section contains
   the most AI keywords.' That's a trap."

Instead, we reason about:
  1. What the career *descriptions* say (production vs research vs non-tech)
  2. Career trajectory quality (product companies, role progression)
  3. Skill-experience coherence (not just keyword presence)
  4. Behavioral signals (engagement, availability, responsiveness)
  5. Red-flag detection (honeypots, keyword stuffing, impossible profiles)
  6. Logistical fit (location, notice period, salary, work mode)

Constraints: CPU-only, <5 min, <16 GB RAM, no network calls.
"""

import json
import csv
import re
import sys
import math
import heapq
from datetime import datetime, date
from collections import Counter

# =============================================================================
# CONSTANTS — derived from deep JD analysis
# =============================================================================

# Reference date for recency calculations
REF_DATE = date(2026, 5, 24)

# --- CONSULTING FIRMS (JD explicitly says consulting-only is a disqualifier) ---
CONSULTING_FIRMS = {
    'tcs', 'infosys', 'wipro', 'accenture', 'cognizant', 'capgemini',
    'mindtree', 'hcl', 'tech mahindra', 'mphasis', 'persistent systems',
    'l&t infotech', 'ltimindtree', 'tata consultancy services',
    'tata consultancy', 'hexaware', 'cyient', 'zensar', 'niit technologies',
    'birlasoft', 'coforge', 'sonata software', 'mastek',
}

# --- PRODUCT COMPANIES (strong positive signal) ---
PRODUCT_COMPANIES = {
    'razorpay', 'swiggy', 'zomato', 'cred', 'flipkart', 'phonepe',
    'meesho', 'freshworks', 'zoho', 'ola', 'myntra', 'paytm',
    'dream11', 'unacademy', 'sharechat', 'postman', 'browserstack',
    'hasura', 'zerodha', 'groww', 'inmobi', 'haptik', 'vedantu',
    'mad street den', 'nykaa', 'lenskart', 'dunzo', 'jupiter',
    'coinswitch', 'slice', 'khatabook', 'open financial', 'smallcase',
    'cure.fit', 'urban company', 'delhivery', 'pharmeasy', 'netmeds',
    'practo', 'mpl', 'games24x7', 'ixigo', 'cleartrip',
    # Global product cos
    'google', 'meta', 'facebook', 'amazon', 'microsoft', 'apple',
    'netflix', 'uber', 'airbnb', 'spotify', 'stripe', 'linkedin',
    'twitter', 'snap', 'pinterest', 'doordash', 'instacart',
    'databricks', 'snowflake', 'elastic', 'mongodb',
    # AI-native companies
    'salesforce', 'verloop.io', 'verloop', 'glance', 'sarvam ai',
    'yellow.ai', 'yellow ai', 'observe.ai', 'abhinav ai',
    'krutrim', 'niki.ai', 'signzy', 'rephrase.ai', 'gan.ai',
    'upgrad', 'scaler', 'openai', 'anthropic', 'cohere',
    'huggingface', 'hugging face',
}

# --- FICTIONAL COMPANIES in dataset (need to check descriptions for actual work) ---
FICTIONAL_COMPANIES = {
    'initech', 'pied piper', 'hooli', 'dunder mifflin',
    'wayne enterprises', 'acme corp', 'globex inc', 'stark industries',
}

# --- NON-TECH TITLES (hard negative) ---
NON_TECH_TITLES = {
    'marketing manager', 'hr manager', 'accountant', 'sales executive',
    'operations manager', 'customer support', 'graphic designer',
    'content writer', 'mechanical engineer', 'civil engineer',
    'project manager', 'business analyst',
}

# --- ML/AI TECH TITLES (positive signal) ---
ML_TITLES = {
    'ml engineer', 'machine learning engineer', 'ai engineer',
    'senior ai engineer', 'ai specialist', 'ai research engineer',
    'data scientist', 'senior data scientist', 'lead data scientist',
    'nlp engineer', 'search engineer', 'recommendation systems engineer',
    'ranking engineer', 'applied scientist', 'research engineer',
    'ml ops engineer', 'mlops engineer', 'senior nlp engineer',
    'lead ml engineer', 'lead ai engineer', 'machine learning engineer',
    'senior machine learning engineer', 'senior ml engineer',
    'senior data engineer', 'senior research engineer',
}

SENIOR_ML_TITLES = {
    'senior ai engineer', 'senior ml engineer', 'lead data scientist',
    'principal data scientist', 'staff ml engineer', 'ai specialist',
    'recommendation systems engineer', 'search engineer', 'ranking engineer',
    'senior nlp engineer', 'lead ml engineer', 'lead ai engineer',
    'senior machine learning engineer', 'senior research engineer',
}

GENERAL_TECH_TITLES = {
    'software engineer', 'senior software engineer', 'backend engineer',
    'full stack developer', 'tech lead', 'principal engineer',
    'staff engineer', 'data engineer', 'cloud engineer',
    'devops engineer', 'frontend engineer', 'java developer',
    '.net developer', 'mobile developer', 'qa engineer', 'data analyst',
}

# =============================================================================
# SKILL TAXONOMY — multi-tiered with semantic grouping
# =============================================================================

# Tier 1: Core must-have skills (JD: "things you absolutely need")
TIER1_SKILLS = {
    # Embeddings & retrieval
    'embeddings': 1.0, 'sentence-transformers': 1.0, 'sentence transformers': 1.0,
    'bge': 0.9, 'e5': 0.9, 'openai embeddings': 0.9,
    # Vector DBs
    'pinecone': 1.0, 'weaviate': 1.0, 'qdrant': 1.0, 'milvus': 1.0,
    'faiss': 0.9, 'opensearch': 0.8, 'elasticsearch': 0.7,
    # Core concepts
    'vector search': 1.0, 'vector database': 1.0, 'hybrid search': 1.0,
    'dense retrieval': 1.0, 'semantic search': 1.0, 'bm25': 0.9,
    # Ranking & retrieval
    'information retrieval': 1.0, 'learning-to-rank': 1.0, 'learning to rank': 1.0,
    'ndcg': 1.0, 'mrr': 0.9, 'a/b testing': 0.8, 'ab testing': 0.8,
    # Python
    'python': 0.5,
}

# Tier 2: Nice-to-have skills (JD: "things we'd like you to have")
TIER2_SKILLS = {
    'fine-tuning': 0.6, 'fine tuning': 0.6, 'fine-tuning llms': 0.7,
    'lora': 0.7, 'qlora': 0.7, 'peft': 0.7,
    'xgboost': 0.6, 'lightgbm': 0.5, 'catboost': 0.5,
    'rag': 0.6, 'retrieval augmented generation': 0.6,
    'langchain': 0.3, 'llamaindex': 0.4, 'llama index': 0.4,
    'haystack': 0.5, 'mlflow': 0.4, 'mlops': 0.4,
    'prompt engineering': 0.3, 'wandb': 0.3, 'weights & biases': 0.3,
    'kubeflow': 0.4,
}

# Tier 3: Domain knowledge signals
TIER3_SKILLS = {
    'nlp': 0.5, 'natural language processing': 0.5, 'text mining': 0.4,
    'recommendation': 0.7, 'recommendation system': 0.8, 'recommendation systems': 0.8,
    'recommendation engine': 0.8,
    'ranking': 0.7, 'search': 0.5, 'retrieval': 0.7,
    'bert': 0.4, 'transformers': 0.5, 'huggingface': 0.5, 'hugging face': 0.5,
    'hugging face transformers': 0.5,
    'pytorch': 0.4, 'tensorflow': 0.3, 'scikit-learn': 0.3,
    'machine learning': 0.3, 'deep learning': 0.4,
    'llm': 0.3, 'large language model': 0.3, 'gpt': 0.2,
    'collaborative filtering': 0.6, 'content-based filtering': 0.5,
}

# Anti-signals: skills that indicate wrong domain focus
ANTI_SKILLS = {
    'computer vision': -0.3, 'image classification': -0.2, 'object detection': -0.2,
    'speech recognition': -0.3, 'tts': -0.3, 'speech synthesis': -0.3,
    'robotics': -0.4, 'slam': -0.4, 'ros': -0.4,
    'gans': -0.2, 'image segmentation': -0.2, 'video processing': -0.2,
}

ALL_SKILLS = {}
ALL_SKILLS.update(TIER1_SKILLS)
ALL_SKILLS.update(TIER2_SKILLS)
ALL_SKILLS.update(TIER3_SKILLS)
ALL_SKILLS.update(ANTI_SKILLS)

# =============================================================================
# PRODUCTION EXPERIENCE SIGNALS (from career descriptions)
# =============================================================================

# Keywords indicating production/shipping experience
PRODUCTION_SIGNALS = [
    'production', 'deployed', 'shipped', 'served', 'serving',
    'real users', 'real-world', 'user-facing', 'customer-facing',
    'at scale', 'scale', 'latency', 'throughput', 'sla',
    'a/b test', 'online experiment', 'canary', 'rollout',
    'monitoring', 'alerting', 'on-call', 'incident',
    'ci/cd', 'pipeline', 'etl', 'data pipeline',
    'api', 'microservice', 'system design',
]

# Keywords indicating retrieval/ranking/search domain
RETRIEVAL_DOMAIN_SIGNALS = [
    'retrieval', 'ranking', 'search', 'recommendation',
    'embeddings', 'vector', 'index', 'indexing',
    'query', 'rerank', 're-rank', 'candidate generation',
    'matching', 'relevance', 'recall', 'precision',
    'bm25', 'tf-idf', 'tfidf', 'inverted index',
    'collaborative filtering', 'content-based filtering',
    'click-through', 'ctr', 'conversion',
    'personalization', 'feed', 'discovery',
]

# Keywords indicating ML/AI work (not just using AI tools)
ML_ENGINEERING_SIGNALS = [
    'model training', 'model serving', 'fine-tun', 'fine tun',
    'embedding', 'feature engineering', 'feature store',
    'training pipeline', 'inference', 'batch prediction',
    'online prediction', 'model evaluation', 'eval framework',
    'benchmark', 'ablation', 'hyperparameter',
    'gpu', 'cuda', 'distributed training',
    'ml pipeline', 'mlops', 'ml ops', 'experiment tracking',
    'wandb', 'mlflow', 'kubeflow',
    'neural network', 'transformer', 'attention mechanism',
    'loss function', 'gradient', 'backprop',
]

# Keywords indicating research-only (no production)
RESEARCH_ONLY_SIGNALS = [
    'published paper', 'publication', 'conference paper',
    'research paper', 'thesis', 'dissertation',
    'lab', 'academic', 'postdoc', 'phd',
    'theoretical', 'proof of concept only',
]

# =============================================================================
# SCORING FUNCTIONS
# =============================================================================

def _parse_date(date_str):
    """Parse a date string to a date object."""
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None

def _count_pattern_hits(text, patterns):
    """Count how many patterns appear in the text."""
    count = 0
    matched = []
    for pat in patterns:
        if pat in text:
            count += 1
            matched.append(pat)
    return count, matched


def score_technical_fit(candidate):
    """
    Score 0-1: How well does this candidate's skills and descriptions
    match the JD's technical requirements?
    
    Key insight: we weight DESCRIPTION-based signals higher than
    skill-list signals, because keyword stuffing is a known trap.
    """
    skills = candidate.get('skills', [])
    career = candidate.get('career_history', [])
    profile = candidate.get('profile', {})
    
    # --- Skill-list scoring (weight: 40%) ---
    skill_score = 0.0
    skill_names = []
    matched_skill_names = []
    
    for s in skills:
        name = s.get('name', '').lower().strip()
        skill_names.append(name)
        prof = s.get('proficiency', 'beginner')
        dur = s.get('duration_months', 0)
        
        # Proficiency multiplier
        prof_mult = {'beginner': 0.3, 'intermediate': 0.6, 'advanced': 0.85, 'expert': 1.0}.get(prof, 0.3)
        
        # Duration gives credibility (but cap it)
        dur_mult = min(dur / 36, 1.0) if dur > 0 else 0.1
        
        # Check all skills for best match
        best_val = 0.0
        for kw, base_val in ALL_SKILLS.items():
            if name == kw or kw in name or name in kw:
                if abs(base_val) > abs(best_val):
                    best_val = base_val
        
        if best_val != 0:
            contribution = best_val * prof_mult * dur_mult
            skill_score += contribution
            if best_val > 0:
                matched_skill_names.append(name)
    
    # Cap and normalize skill score
    skill_score = min(max(skill_score / 5.0, 0), 1.0)
    
    # --- Description-based scoring (weight: 50%) ---
    all_desc = ' '.join(j.get('description', '') for j in career).lower()
    headline = profile.get('headline', '').lower()
    summary = profile.get('summary', '').lower()
    all_text = f"{headline} {summary} {all_desc}"
    
    # Production signals in descriptions
    prod_hits, prod_matched = _count_pattern_hits(all_desc, PRODUCTION_SIGNALS)
    prod_score = min(prod_hits / 5.0, 1.0)
    
    # Retrieval domain signals
    retr_hits, retr_matched = _count_pattern_hits(all_text, RETRIEVAL_DOMAIN_SIGNALS)
    retr_score = min(retr_hits / 4.0, 1.0)
    
    # ML engineering signals
    ml_hits, ml_matched = _count_pattern_hits(all_text, ML_ENGINEERING_SIGNALS)
    ml_score = min(ml_hits / 4.0, 1.0)
    
    desc_score = (prod_score * 0.35 + retr_score * 0.40 + ml_score * 0.25)
    
    # --- Title-based scoring (weight: 10%) ---
    curr_title = profile.get('current_title', '').lower()
    title_score = 0.0
    if curr_title in SENIOR_ML_TITLES:
        title_score = 1.0
    elif curr_title in ML_TITLES:
        title_score = 0.85
    elif any(curr_title.startswith(prefix) for prefix in ('senior ', 'lead ', 'staff ', 'principal ')):
        # Senior variant of a known title
        base_title = curr_title.split(' ', 1)[-1] if ' ' in curr_title else curr_title
        if base_title in ML_TITLES or base_title in GENERAL_TECH_TITLES:
            title_score = 0.9
        else:
            title_score = 0.3
    elif curr_title in GENERAL_TECH_TITLES:
        title_score = 0.3
    elif curr_title in NON_TECH_TITLES:
        title_score = 0.0
    else:
        title_score = 0.15
    
    # Combine
    technical_score = skill_score * 0.40 + desc_score * 0.50 + title_score * 0.10
    
    details = {
        'skill_score': round(skill_score, 3),
        'desc_score': round(desc_score, 3),
        'title_score': round(title_score, 3),
        'matched_skills': matched_skill_names[:5],
        'prod_signals': prod_matched[:3],
        'retr_signals': retr_matched[:3],
        'ml_signals': ml_matched[:3],
    }
    
    return technical_score, details


def score_career_trajectory(candidate):
    """
    Score 0-1: Career trajectory quality.
    
    Rewards:
    - Product company experience (vs consulting-only)
    - Progressive roles showing growth
    - Reasonable tenure (not title-chasing)
    - Applied ML roles (not pure research)
    
    Penalizes:
    - Consulting-only career
    - Title chasing (many short stints)
    - Pure research without production
    - Non-tech career path
    """
    career = candidate.get('career_history', [])
    profile = candidate.get('profile', {})
    yoe = profile.get('years_of_experience', 0)
    
    if not career:
        return 0.0, {'reason': 'no_career_history'}
    
    companies = [j.get('company', '').lower() for j in career]
    titles = [j.get('title', '').lower() for j in career]
    descriptions = [j.get('description', '').lower() for j in career]
    durations = [j.get('duration_months', 0) for j in career]
    industries = [j.get('industry', '').lower() for j in career]
    company_sizes = [j.get('company_size', '') for j in career]
    
    score = 0.5  # Start neutral
    concerns = []
    highlights = []
    
    # --- Company type analysis ---
    product_exp = 0
    consulting_exp = 0
    startup_exp = 0
    
    for i, comp in enumerate(companies):
        dur = durations[i]
        if any(pc in comp for pc in PRODUCT_COMPANIES):
            product_exp += dur
            highlights.append(f"product company ({career[i].get('company', '')})")
        elif any(cf in comp for cf in CONSULTING_FIRMS):
            consulting_exp += dur
        
        size = company_sizes[i]
        if size in ('1-10', '11-50', '51-200'):
            startup_exp += dur
    
    total_months = sum(durations) if durations else 1
    
    if product_exp > 0:
        score += 0.15 * min(product_exp / total_months, 1.0)
    
    # Consulting-only penalty (JD: explicit disqualifier)
    if consulting_exp == total_months and total_months > 0:
        score -= 0.35
        concerns.append("Career entirely at consulting firms")
    elif consulting_exp > total_months * 0.7:
        score -= 0.15
        concerns.append("Mostly consulting background")
    
    # Startup experience is a positive for Series A company
    if startup_exp > 24:
        score += 0.05
    
    # --- Title progression analysis ---
    # Check for title chasing (JD: "title chasers" are not wanted)
    if len(career) >= 4 and yoe < 7:
        avg_tenure = total_months / len(career)
        if avg_tenure < 18:
            score -= 0.10
            concerns.append("Frequent job changes (avg tenure <18 months)")
    
    # --- Tech vs non-tech career path ---
    tech_roles = sum(1 for t in titles if t in ML_TITLES or t in GENERAL_TECH_TITLES)
    nontech_roles = sum(1 for t in titles if t in NON_TECH_TITLES)
    
    if nontech_roles == len(titles) and len(titles) > 0:
        score -= 0.30
        concerns.append("Entirely non-technical career path")
    elif tech_roles == 0 and len(titles) > 0:
        score -= 0.15
    
    # --- Research-only check ---
    all_desc = ' '.join(descriptions)
    research_hits, _ = _count_pattern_hits(all_desc, RESEARCH_ONLY_SIGNALS)
    prod_hits, _ = _count_pattern_hits(all_desc, PRODUCTION_SIGNALS)
    
    if research_hits >= 3 and prod_hits == 0:
        score -= 0.15
        concerns.append("Purely research background, no production deployment")
    
    # --- Industry relevance ---
    software_exp = sum(durations[i] for i, ind in enumerate(industries)
                       if 'software' in ind or 'technology' in ind or 'ai' in ind or 'saas' in ind)
    if software_exp > total_months * 0.5:
        score += 0.05
    
    score = max(0, min(1, score))
    
    details = {
        'product_months': product_exp,
        'consulting_months': consulting_exp,
        'highlights': highlights[:2],
        'concerns': concerns[:2],
    }
    
    return score, details


def score_experience_fit(candidate):
    """
    Score 0-1: How well does their experience level match the JD?
    
    JD says 5-9 years ideal, but considers 4 and 10+ if other signals strong.
    """
    yoe = candidate.get('profile', {}).get('years_of_experience', 0)
    
    # Optimal: 5-9 years
    if 5 <= yoe <= 9:
        # Peak around 6-8
        if 6 <= yoe <= 8:
            score = 1.0
        elif 5 <= yoe < 6:
            score = 0.9
        else:  # 8-9
            score = 0.85
    elif 4 <= yoe < 5:
        score = 0.65
    elif 9 < yoe <= 12:
        score = 0.55
    elif 3 <= yoe < 4:
        score = 0.35
    elif 12 < yoe <= 15:
        score = 0.30
    elif yoe < 3:
        score = 0.10
    else:
        score = 0.15
    
    return score, {'yoe': yoe}


def score_behavioral_signals(candidate):
    """
    Score 0-1: Platform engagement and availability signals.
    
    JD: "A perfect-on-paper candidate who hasn't logged in for 6 months
    and has a 5% recruiter response rate is, for hiring purposes, not
    actually available. Down-weight them appropriately."
    """
    signals = candidate.get('redrob_signals', {})
    
    score = 0.5  # Start neutral
    concerns = []
    highlights = []
    
    # --- Recency of activity (critical) ---
    last_active = _parse_date(signals.get('last_active_date'))
    if last_active:
        days_inactive = (REF_DATE - last_active).days
        if days_inactive < 7:
            score += 0.15
            highlights.append("Active within the last week")
        elif days_inactive < 30:
            score += 0.10
            highlights.append("Active within last month")
        elif days_inactive < 90:
            score += 0.05
        elif days_inactive > 365:
            score -= 0.35
            concerns.append(f"Inactive for over a year ({days_inactive} days)")
        elif days_inactive > 180:
            score -= 0.20
            concerns.append(f"Inactive for {days_inactive} days")
    
    # --- Recruiter response rate (critical) ---
    resp_rate = signals.get('recruiter_response_rate', 0.5)
    if resp_rate >= 0.8:
        score += 0.10
        highlights.append(f"Excellent response rate ({resp_rate:.0%})")
    elif resp_rate >= 0.5:
        score += 0.05
    elif resp_rate < 0.15:
        score -= 0.15
        concerns.append(f"Very low response rate ({resp_rate:.0%})")
    elif resp_rate < 0.30:
        score -= 0.05
    
    # --- Open to work ---
    if signals.get('open_to_work_flag', False):
        score += 0.05
        highlights.append("Marked as open to work")
    
    # --- Profile completeness ---
    completeness = signals.get('profile_completeness_score', 50)
    if completeness >= 85:
        score += 0.05
    elif completeness < 40:
        score -= 0.05
    
    # --- Response time ---
    resp_time = signals.get('avg_response_time_hours', 48)
    if resp_time < 12:
        score += 0.05
    elif resp_time > 120:
        score -= 0.05
        concerns.append(f"Slow response time ({resp_time:.0f}h avg)")
    
    # --- Interview completion (reliability signal) ---
    interview_rate = signals.get('interview_completion_rate', 0.5)
    if interview_rate >= 0.9:
        score += 0.05
    elif interview_rate < 0.4:
        score -= 0.05
        concerns.append(f"Low interview completion rate ({interview_rate:.0%})")
    
    # --- GitHub activity (positive signal for engineering roles) ---
    github = signals.get('github_activity_score', -1)
    if github >= 50:
        score += 0.05
        highlights.append(f"Active GitHub (score {github})")
    elif github >= 20:
        score += 0.02
    # No penalty for no GitHub — many good engineers don't have public repos
    
    # --- Saved by recruiters (market validation) ---
    saved = signals.get('saved_by_recruiters_30d', 0)
    if saved >= 10:
        score += 0.05
    elif saved >= 5:
        score += 0.02
    
    # --- Verification signals ---
    if signals.get('verified_email') and signals.get('verified_phone'):
        score += 0.03
    if signals.get('linkedin_connected'):
        score += 0.02
    
    score = max(0, min(1, score))
    
    details = {
        'highlights': highlights[:2],
        'concerns': concerns[:2],
        'resp_rate': resp_rate,
    }
    
    return score, details


def score_logistics(candidate):
    """
    Score 0-1: Location, notice period, salary, work mode fit.
    """
    profile = candidate.get('profile', {})
    signals = candidate.get('redrob_signals', {})
    
    score = 0.5
    highlights = []
    concerns = []
    
    # --- Location ---
    location = profile.get('location', '').lower()
    country = profile.get('country', '').lower()
    
    # JD: Pune/Noida preferred, flexible for Tier-1 Indian cities
    target_cities = ['noida', 'pune']
    tier1_cities = ['delhi', 'mumbai', 'bangalore', 'bengaluru', 'hyderabad',
                    'gurgaon', 'gurugram', 'chennai', 'kolkata']
    
    if any(city in location for city in target_cities):
        score += 0.20
        highlights.append(f"Located in target city ({profile.get('location')})")
    elif any(city in location for city in tier1_cities):
        score += 0.10
        highlights.append(f"Tier-1 Indian city ({profile.get('location')})")
    elif country == 'india':
        if signals.get('willing_to_relocate', False):
            score += 0.05
        else:
            pass  # Neutral for India non-metro
    else:
        # Outside India
        if signals.get('willing_to_relocate', False):
            score -= 0.05
            concerns.append("Outside India, willing to relocate")
        else:
            score -= 0.15
            concerns.append("Outside India, not willing to relocate")
    
    # --- Notice period ---
    notice = signals.get('notice_period_days', 90)
    if notice <= 30:
        score += 0.10
        highlights.append(f"Short notice period ({notice} days)")
    elif notice <= 60:
        score += 0.03
    elif notice > 90:
        score -= 0.08
        concerns.append(f"Long notice period ({notice} days)")
    
    # --- Work mode ---
    pref = signals.get('preferred_work_mode', 'flexible')
    if pref in ('hybrid', 'flexible'):
        score += 0.03
    elif pref == 'remote':
        score -= 0.02
    
    score = max(0, min(1, score))
    
    details = {
        'highlights': highlights[:2],
        'concerns': concerns[:2],
        'notice': notice,
        'location': profile.get('location', 'Unknown'),
    }
    
    return score, details


def detect_honeypot(candidate):
    """
    Returns (is_honeypot: bool, flags: list).
    
    Honeypots have "subtly impossible profiles" per the spec:
    - 8 years at a company founded 3 years ago
    - Expert in 10 skills with 0 years used
    - Other internal contradictions
    """
    flags = []
    profile = candidate.get('profile', {})
    skills = candidate.get('skills', [])
    career = candidate.get('career_history', [])
    signals = candidate.get('redrob_signals', {})
    yoe = profile.get('years_of_experience', 0)
    
    # --- Check 1: Expert in many skills with 0 duration ---
    expert_zero = sum(
        1 for s in skills
        if s.get('proficiency') == 'expert' and s.get('duration_months', 1) == 0
    )
    if expert_zero >= 5:
        flags.append(f"Expert in {expert_zero} skills with 0 months used")
    
    # --- Check 2: Impossibly many expert-level skills ---
    expert_count = sum(1 for s in skills if s.get('proficiency') == 'expert')
    if expert_count >= 10:
        flags.append(f"Claims expert in {expert_count} skills")
    
    # --- Check 3: Job duration exceeds total YOE significantly ---
    for j in career:
        dur = j.get('duration_months', 0)
        if dur > (yoe * 12 + 36):
            flags.append(f"Job at {j.get('company')} is {dur} months but total YOE is {yoe} years")
    
    # --- Check 4: Expert claims but terrible assessment scores ---
    assessments = signals.get('skill_assessment_scores', {})
    expert_low_assessment = 0
    for s in skills:
        name = s.get('name', '')
        if s.get('proficiency') == 'expert' and name in assessments:
            if assessments[name] < 25:
                expert_low_assessment += 1
    if expert_low_assessment >= 3:
        flags.append(f"Expert claims but low assessment scores in {expert_low_assessment} skills")
    
    # --- Check 5: Total skill months impossibly high relative to YOE ---
    total_skill_months = sum(s.get('duration_months', 0) for s in skills)
    # Allow some parallelism (3x YOE is very generous), but 5x+ is suspicious
    if len(skills) >= 8 and total_skill_months > yoe * 12 * 5 and yoe > 0:
        flags.append(f"Total skill months ({total_skill_months}) is {total_skill_months/(yoe*12):.1f}x YOE")
    
    # --- Check 6: Contradictory title/description ---
    curr_title = profile.get('current_title', '').lower()
    if career:
        first_desc = career[0].get('description', '').lower()
        # Marketing Manager whose description is about building ML systems
        if curr_title in NON_TECH_TITLES:
            ml_in_desc, _ = _count_pattern_hits(first_desc, ML_ENGINEERING_SIGNALS)
            if ml_in_desc >= 3:
                # This is actually a keyword stuffer, not honeypot
                pass
    
    # --- Check 7: Signup date after last_active_date ---
    signup = _parse_date(signals.get('signup_date'))
    last_active = _parse_date(signals.get('last_active_date'))
    if signup and last_active and signup > last_active:
        flags.append("Signup date is after last active date")
    
    is_honeypot = len(flags) >= 2 or (len(flags) == 1 and ('Expert in' in flags[0] or 'expert' in flags[0].lower()))
    
    return is_honeypot, flags


def detect_keyword_stuffer(candidate):
    """
    Detects the "keyword stuffer" trap from the JD:
    "A candidate who has all the AI keywords listed as skills but whose
    title is 'Marketing Manager' is not a fit, no matter how perfect
    their skill list looks."
    """
    profile = candidate.get('profile', {})
    career = candidate.get('career_history', [])
    skills = candidate.get('skills', [])
    
    curr_title = profile.get('current_title', '').lower()
    all_titles = [j.get('title', '').lower() for j in career]
    
    # Count ML/AI skills
    ml_skill_count = 0
    for s in skills:
        name = s.get('name', '').lower()
        if name in ALL_SKILLS and ALL_SKILLS.get(name, 0) > 0:
            ml_skill_count += 1
    
    # Non-tech title with many ML skills = keyword stuffer
    if curr_title in NON_TECH_TITLES and ml_skill_count >= 5:
        return True, f"Non-technical title '{profile.get('current_title')}' with {ml_skill_count} ML skills listed"
    
    # All career titles are non-tech but has ML skills
    if all_titles and all(t in NON_TECH_TITLES for t in all_titles) and ml_skill_count >= 4:
        return True, f"Entire career in non-tech roles with {ml_skill_count} ML skills"
    
    # Description mismatch: non-tech descriptions but ML skills
    all_desc = ' '.join(j.get('description', '') for j in career).lower()
    ml_desc_hits, _ = _count_pattern_hits(all_desc, ML_ENGINEERING_SIGNALS + RETRIEVAL_DOMAIN_SIGNALS)
    if ml_skill_count >= 5 and ml_desc_hits == 0:
        return True, f"{ml_skill_count} ML skills but zero ML/retrieval signals in career descriptions"
    
    return False, ""


# =============================================================================
# REASONING GENERATOR — specific, honest, varied
# =============================================================================

def generate_reasoning(candidate, scores, details, rank):
    """
    Generate specific, honest, varied reasoning per the spec requirements:
    - Reference specific facts from the candidate's profile
    - Connect to specific JD requirements
    - Acknowledge gaps honestly
    - No hallucination
    - Vary between candidates
    - Tone matches rank
    """
    profile = candidate.get('profile', {})
    signals = candidate.get('redrob_signals', {})
    career = candidate.get('career_history', [])
    skills = candidate.get('skills', [])
    
    parts = []
    
    # --- Core identity ---
    title = profile.get('current_title', 'Unknown')
    company = profile.get('current_company', 'Unknown')
    yoe = profile.get('years_of_experience', 0)
    location = profile.get('location', 'Unknown')
    
    # --- Technical highlights ---
    tech_details = details.get('technical', {})
    matched = tech_details.get('matched_skills', [])
    prod_sig = tech_details.get('prod_signals', [])
    retr_sig = tech_details.get('retr_signals', [])
    
    # --- Build first sentence: identity + technical fit ---
    if rank <= 10:
        if matched:
            parts.append(f"{title} at {company} with {yoe:.1f} years experience and demonstrated proficiency in {', '.join(matched[:3])}.")
        else:
            parts.append(f"{title} at {company} with {yoe:.1f} years of applied ML/AI experience.")
        
        if retr_sig:
            parts.append(f"Career shows hands-on {' and '.join(retr_sig[:2])} work matching JD's core retrieval/ranking requirements.")
        elif prod_sig:
            parts.append(f"Has production deployment experience ({', '.join(prod_sig[:2])}).")
    elif rank <= 30:
        parts.append(f"{yoe:.1f}-year {title} at {company}")
        if matched:
            parts.append(f"with relevant skills in {', '.join(matched[:3])}.")
        else:
            parts.append("with relevant ML background.")
        if retr_sig:
            parts.append(f"Career includes {retr_sig[0]} experience aligning with JD requirements.")
    elif rank <= 60:
        parts.append(f"{title} at {company} with {yoe:.1f} years experience;")
        if matched:
            parts.append(f"brings {', '.join(matched[:2])} skills relevant to the retrieval/ranking role.")
        else:
            parts.append("has adjacent technical skills for the role.")
        if retr_sig:
            parts.append(f"Description mentions {retr_sig[0]}.")
        elif prod_sig:
            parts.append(f"Shows {prod_sig[0]} experience.")
    else:
        parts.append(f"{title} at {company} ({yoe:.1f} yrs);")
        if matched:
            parts.append(f"has {', '.join(matched[:2])} skills.")
        else:
            parts.append("has some ML-adjacent experience.")
        if retr_sig:
            parts.append(f"Career touches on {retr_sig[0]}.")
    
    # --- Highlights (all ranks) ---
    career_details = details.get('career', {})
    career_highlights = career_details.get('highlights', [])
    if career_highlights:
        parts.append(f"Prior {career_highlights[0]}.")
    
    logistics_details = details.get('logistics', {})
    log_highlights = logistics_details.get('highlights', [])
    if log_highlights and rank <= 50:
        parts.append(log_highlights[0] + ".")
    
    behavioral_details = details.get('behavioral', {})
    beh_highlights = behavioral_details.get('highlights', [])
    if beh_highlights and rank <= 30:
        parts.append(beh_highlights[0] + ".")
    
    # --- Honest concerns (all ranks) ---
    all_concerns = []
    for key in ['career', 'logistics', 'behavioral']:
        d = details.get(key, {})
        all_concerns.extend(d.get('concerns', []))
    
    if all_concerns:
        concern = all_concerns[0]
        if rank <= 30:
            parts.append(f"Some concern: {concern.lower()}.")
        elif rank <= 70:
            parts.append(f"Concern: {concern.lower()}.")
        else:
            parts.append(f"Notable gap: {concern.lower()}.")
    
    reasoning = ' '.join(parts)
    # Clean up
    reasoning = reasoning.replace('  ', ' ').replace(' ;', ';').replace('..', '.').strip()
    
    # Ensure it's not too long
    if len(reasoning) > 350:
        reasoning = reasoning[:347] + "..."
    
    # Ensure it's quoted-safe for CSV
    reasoning = reasoning.replace('"', "'")
    
    return reasoning


# =============================================================================
# MAIN SCORING PIPELINE
# =============================================================================

def score_candidate(candidate):
    """
    Full scoring pipeline. Returns (final_score, details_dict) or (-1, {}) for rejects.
    """
    # --- Gate 1: Honeypot detection ---
    is_hp, hp_flags = detect_honeypot(candidate)
    if is_hp:
        return -1, {'rejected': 'honeypot', 'flags': hp_flags}
    
    # --- Gate 2: Keyword stuffer detection ---
    is_stuffer, stuffer_reason = detect_keyword_stuffer(candidate)
    if is_stuffer:
        return -2, {'rejected': 'keyword_stuffer', 'reason': stuffer_reason}
    
    # --- Score each dimension ---
    tech_score, tech_details = score_technical_fit(candidate)
    career_score, career_details = score_career_trajectory(candidate)
    exp_score, exp_details = score_experience_fit(candidate)
    behav_score, behav_details = score_behavioral_signals(candidate)
    log_score, log_details = score_logistics(candidate)
    
    # --- Gate 3: Zero technical fit = don't rank ---
    if tech_score < 0.05:
        return -3, {'rejected': 'no_technical_fit'}
    
    # --- Weighted combination ---
    # NDCG@10 has 50% weight, so top candidates MUST have strong technical + career fit
    # Behavioral and logistics are differentiators, not primary drivers
    final_score = (
        tech_score   * 0.40 +   # Technical fit is king
        career_score * 0.25 +   # Career trajectory matters
        exp_score    * 0.15 +   # Experience level alignment
        behav_score  * 0.12 +   # Behavioral signals (availability)
        log_score    * 0.08     # Logistics (location, notice)
    )
    
    details = {
        'technical': tech_details,
        'career': career_details,
        'experience': exp_details,
        'behavioral': behav_details,
        'logistics': log_details,
        'sub_scores': {
            'tech': round(tech_score, 3),
            'career': round(career_score, 3),
            'exp': round(exp_score, 3),
            'behav': round(behav_score, 3),
            'log': round(log_score, 3),
        }
    }
    
    return final_score, details


def main():
    if len(sys.argv) < 3:
        print("Usage: python rank_v2.py <candidates.jsonl> <output.csv>")
        sys.exit(1)
    
    in_file = sys.argv[1]
    out_file = sys.argv[2]
    
    print(f"[1/4] Loading and scoring candidates from {in_file}...")
    
    # Use a min-heap to efficiently track top 100
    top_heap = []  # (score, candidate_id, candidate_obj, details)
    
    total = 0
    rejected_hp = 0
    rejected_stuffer = 0
    rejected_nofit = 0
    scored = 0
    
    with open(in_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            cand = json.loads(line)
            cid = cand.get('candidate_id', '')
            
            score, details = score_candidate(cand)
            
            if score == -1:
                rejected_hp += 1
                continue
            elif score == -2:
                rejected_stuffer += 1
                continue
            elif score == -3:
                rejected_nofit += 1
                continue
            
            scored += 1
            
            # Store in heap (min-heap, so we keep the largest 100)
            entry = (score, cid, cand, details)
            if len(top_heap) < 100:
                heapq.heappush(top_heap, entry)
            elif score > top_heap[0][0]:
                heapq.heappushpop(top_heap, entry)
            
            if total % 10000 == 0:
                print(f"  Processed {total} candidates...")
    
    print(f"\n[2/4] Scoring complete:")
    print(f"  Total: {total}")
    print(f"  Scored: {scored}")
    print(f"  Rejected (honeypot): {rejected_hp}")
    print(f"  Rejected (keyword stuffer): {rejected_stuffer}")
    print(f"  Rejected (no tech fit): {rejected_nofit}")
    
    # Sort descending by score, then by candidate_id ascending for tiebreaking
    top_100 = sorted(top_heap, key=lambda x: (-x[0], x[1]))
    
    print(f"\n[3/4] Generating reasoning and writing {out_file}...")
    
    # Normalize scores to 0-1 range with enough precision to avoid ties
    max_score = top_100[0][0] if top_100 else 1.0
    min_score = top_100[-1][0] if top_100 else 0.0
    score_range = max_score - min_score if max_score > min_score else 1.0
    
    with open(out_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        
        prev_norm = 2.0  # Start above 1.0 so first entry always works
        for rank, (score, cid, cand, details) in enumerate(top_100, start=1):
            reasoning = generate_reasoning(cand, score, details, rank)
            # Normalize to 0-1 range
            normalized = (score - min_score) / score_range if score_range > 0 else 0.5
            # Scale to 0.1 - 1.0 for readability
            normalized = 0.1 + normalized * 0.9
            # Use 6 decimals to reduce tie probability
            normalized = round(normalized, 6)
            # Ensure strict non-increasing (handle floating-point ties)
            if normalized >= prev_norm:
                normalized = prev_norm - 0.000001
            prev_norm = normalized
            writer.writerow([cid, rank, normalized, reasoning])
    
    print(f"\n[4/4] Done! Top 5 candidates:")
    for rank, (score, cid, cand, details) in enumerate(top_100[:5], start=1):
        p = cand['profile']
        subs = details.get('sub_scores', {})
        print(f"  #{rank}: {cid} | {p.get('current_title')} @ {p.get('current_company')} | "
              f"{p.get('years_of_experience')} yrs | {p.get('location')} | "
              f"tech={subs.get('tech')}, career={subs.get('career')}, "
              f"exp={subs.get('exp')}, behav={subs.get('behav')}, log={subs.get('log')}")
    
    print(f"\nSubmission written to {out_file}")
    print("Run: python validate_submission.py", out_file)


if __name__ == "__main__":
    main()
