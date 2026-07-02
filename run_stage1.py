import pandas as pd
from datetime import datetime
from stage1_filter import process_candidates

def preprocess_raw_jsonl(raw_df):
    """Flattens the nested raw JSONL into the DataFrame schema expected by process_candidates"""
    print("Flattening raw dataframe...")
    raw_df['current_title'] = raw_df['profile'].apply(lambda x: x.get('current_title', '') if isinstance(x, dict) else '')
    raw_df['resume_text'] = raw_df['profile'].apply(lambda x: x.get('summary', '') if isinstance(x, dict) else '')
    
    def get_companies(ch):
        if not isinstance(ch, list): return ''
        return ', '.join([c.get('company', '') for c in ch if isinstance(c, dict)])
    
    raw_df['companies_worked'] = raw_df['career_history'].apply(get_companies)
    
    # Use 2026-06-20 as the reference date based on the challenge timeline
    ref_date = datetime(2026, 6, 20)
    def get_days_since_login(rs):
        if not isinstance(rs, dict): return 0
        last_active = rs.get('last_active_date')
        if last_active:
            try:
                d = datetime.strptime(last_active, '%Y-%m-%d')
                return (ref_date - d).days
            except:
                pass
        return 0
        i
    raw_df['days_since_login'] = raw_df['redrob_signals'].apply(get_days_since_login)
    raw_df['response_rate'] = raw_df['redrob_signals'].apply(lambda x: x.get('recruiter_response_rate', 0.0) if isinstance(x, dict) else 0.0)
    
    return raw_df[['candidate_id', 'resume_text', 'current_title', 'companies_worked', 'days_since_login', 'response_rate']]

def main():
    print("Loading JD...")
    # Load the JD from the extracted text file
    with open('/Users/ayushrai/.gemini/antigravity-ide/brain/642adc40-9a86-4262-84cb-4611c6b3577d/scratch/job_description.txt', 'r') as f:
        jd_text = f.read()
    
    print("Loading Candidates DataFrame...")
    raw_df = pd.read_json('candidates.jsonl', lines=True)
    candidates_df = preprocess_raw_jsonl(raw_df)
    
    print("Running process_candidates()...")
    top_1000 = process_candidates(jd_text, candidates_df)
    
    print("Saving to stage1_top_1000.csv...")
    # Save the 1000 candidates to CSV
    top_1000.to_csv('stage1_top_1000.csv', index=False)
    print("Done! Check stage1_top_1000.csv for the results.")

if __name__ == "__main__":
    main()
