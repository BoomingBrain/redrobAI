import pandas as pd
import json
from datetime import datetime
import dateutil.parser

def check_flaws():
    print("Loading submission.csv...")
    submission = pd.read_csv('submission.csv')
    top_100_ids = set(submission['candidate_id'])

    print("Loading candidate profiles from JSONL...")
    profiles = {}
    with open('candidates.jsonl', 'r') as f:
        for line in f:
            data = json.loads(line)
            if data['candidate_id'] in top_100_ids:
                profiles[data['candidate_id']] = data
                if len(profiles) == len(top_100_ids):
                    break

    print("\n--- Checking for Honeypots / Flaws in Work Experience ---")
    
    flaws_found = []
    
    for _, row in submission.iterrows():
        cid = row['candidate_id']
        cand = profiles[cid]
        
        prof = cand.get('profile', {})
        career = cand.get('career_history', [])
        claimed_exp = prof.get('years_of_experience', 0)
        
        # Check 1: Experience Mismatch
        total_months = 0
        for job in career:
            total_months += job.get('duration_months', 0)
        
        calculated_exp = total_months / 12.0
        
        # If claimed experience is off by more than 2 years from calculated, that's a red flag.
        if abs(claimed_exp - calculated_exp) > 2.0:
            flaws_found.append(f"[{cid}] Exp Mismatch: Claimed {claimed_exp} yrs, but career history sums to {calculated_exp:.1f} yrs.")
            
        # Check 2: Impossible dates (Future dates or negative duration)
        current_year = 2026
        for job in career:
            start_date_str = job.get('start_date', '')
            end_date_str = job.get('end_date', '')
            
            try:
                if start_date_str:
                    start_date = dateutil.parser.parse(start_date_str)
                    if start_date.year > current_year:
                        flaws_found.append(f"[{cid}] Future start date: {start_date_str} at {job.get('company')}")
                if end_date_str and end_date_str.lower() != 'present':
                    end_date = dateutil.parser.parse(end_date_str)
                    if end_date.year > current_year:
                        flaws_found.append(f"[{cid}] Future end date: {end_date_str} at {job.get('company')}")
                        
                    if start_date_str:
                        start_date = dateutil.parser.parse(start_date_str)
                        if end_date < start_date:
                            flaws_found.append(f"[{cid}] Negative duration: Ends {end_date_str} before starting {start_date_str}")
            except Exception as e:
                pass
                
        # Check 3: Overlapping Full-Time Roles
        # If they have multiple full-time roles overlapping by more than 6 months.
        # Too complex to parse exact dates accurately here if formats vary, but we can try.
        intervals = []
        for job in career:
            start_date_str = job.get('start_date', '')
            end_date_str = job.get('end_date', '')
            if not start_date_str: continue
            
            try:
                sd = dateutil.parser.parse(start_date_str)
                if end_date_str and end_date_str.lower() != 'present':
                    ed = dateutil.parser.parse(end_date_str)
                else:
                    ed = datetime.now() # approximation
                intervals.append((sd, ed, job.get('company')))
            except:
                pass
                
        # Sort by start date
        intervals.sort(key=lambda x: x[0])
        for i in range(len(intervals)-1):
            curr_sd, curr_ed, curr_company = intervals[i]
            next_sd, next_ed, next_company = intervals[i+1]
            
            # If the next job starts before the current job ends by > 6 months (180 days)
            overlap_days = (curr_ed - next_sd).days
            if overlap_days > 180:
                 flaws_found.append(f"[{cid}] Heavy Overlap: {overlap_days} days between {curr_company} and {next_company}")
                 
    if not flaws_found:
        print("No flaws found! The top 100 are completely clean.")
    else:
        print(f"Found {len(flaws_found)} potential flaws:")
        for flaw in flaws_found:
            print(flaw)

if __name__ == "__main__":
    check_flaws()
