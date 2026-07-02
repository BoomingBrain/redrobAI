import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

def process_candidates(jd_text: str, candidates_df: pd.DataFrame) -> pd.DataFrame:
    """
    Highly optimized CPU-bound function to process 100,000 candidate profiles.
    Filters honeypots, performs fast sparse retrieval (TF-IDF), applies penalty multipliers,
    and returns the top 1,000 most relevant candidates for Stage 2.
    """
    
    # ---------------------------------------------------------
    # Step 1: Vectorized Honeypot Flagging (The Disqualifiers)
    # ---------------------------------------------------------
    
    # 1. The Title Trap
    non_eng_pattern = r'(?i)\b(?:manager|marketing|recruiter)\b'
    eng_pattern = r'(?i)\b(?:engineer|developer|mle)\b'
    title_trap = (
        candidates_df['current_title'].str.contains(non_eng_pattern, regex=True, na=False) & 
        ~candidates_df['current_title'].str.contains(eng_pattern, regex=True, na=False)
    )
    
    # 2. The Pure Consultant Trap
    consulting_regex = r'(?i)^[\s,]*(?:tcs|infosys|wipro|accenture|cognizant|capgemini)(?:[\s,]*(?:tcs|infosys|wipro|accenture|cognizant|capgemini))*[\s,]*$'
    consultant_trap = candidates_df['companies_worked'].str.fullmatch(consulting_regex, na=False)
    
    # 3. The Pure Researcher Trap
    acad_pattern = r'(?i)\b(?:postdoc|thesis|pure research)\b'
    prod_pattern = r'(?i)\b(?:shipped|deployed|production)\b'
    researcher_trap = (
        candidates_df['resume_text'].str.contains(acad_pattern, regex=True, na=False) & 
        ~candidates_df['resume_text'].str.contains(prod_pattern, regex=True, na=False)
    )
    
    # 4. The Ghost Candidate Trap
    ghost_trap = (candidates_df['days_since_login'] > 180) | (candidates_df['response_rate'] < 0.10)
    
    # 5. The Wrapper Trap
    wrapper_pattern = r'(?i)\b(?:langchain|openai)\b'
    foundational_pattern = r'(?i)\b(?:bm25|tf-idf|elasticsearch|xgboost)\b'
    wrapper_trap = (
        candidates_df['resume_text'].str.contains(wrapper_pattern, regex=True, na=False) & 
        ~candidates_df['resume_text'].str.contains(foundational_pattern, regex=True, na=False)
    )
    
    # ---------------------------------------------------------
    # Step 2: Fast Sparse Retrieval (TF-IDF)
    # ---------------------------------------------------------
    
    # Memory optimization: max_features=30000, dtype=np.float32
    vectorizer = TfidfVectorizer(dtype=np.float32, max_features=30000, stop_words='english')
    X_candidates = vectorizer.fit_transform(candidates_df['resume_text'].fillna(''))
    Y_jd = vectorizer.transform([jd_text])
    
    # Fast sparse matrix dot product to get semantic scores
    base_score = X_candidates.dot(Y_jd.T).toarray().ravel()
    candidates_df['base_score'] = base_score
    
    # ---------------------------------------------------------
    # Step 3: Apply Multipliers & Filter
    # ---------------------------------------------------------
    final_score = base_score.copy()
    
    # Multiplier: 0.0 for Hard Rejects (Title, Consultant, Researcher Traps)
    hard_reject_mask = title_trap | consultant_trap | researcher_trap
    final_score = np.where(hard_reject_mask, 0.0, final_score)
    
    # Multiplier: 0.2 for Wrapper Trap
    final_score = np.where(wrapper_trap, final_score * 0.2, final_score)
    
    # Multiplier: 0.5 for Ghost Candidate Trap
    final_score = np.where(ghost_trap, final_score * 0.5, final_score)
    
    # Multiplier: Response Rate
    final_score = final_score * candidates_df['response_rate'].fillna(0.0).values
    candidates_df['final_stage1_score'] = final_score
    
    # Extract top 1000 candidates cleanly
    return candidates_df.nlargest(1000, 'final_stage1_score')
