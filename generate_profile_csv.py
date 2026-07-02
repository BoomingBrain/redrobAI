import pandas as pd
import json

def main():
    print("Loading submission.csv...")
    submission = pd.read_csv('submission.csv')
    top_100_ids = set(submission['candidate_id'])

    print("Loading candidate profiles from JSONL...")
    profiles_text = {}
    with open('candidates.jsonl', 'r') as f:
        for line in f:
            data = json.loads(line)
            cid = data['candidate_id']
            if cid in top_100_ids:
                prof = data.get('profile', {})
                career = data.get('career_history', [])
                
                # Reconstruct the application/resume text
                text_parts = []
                if prof.get('headline'): text_parts.append(prof['headline'])
                if prof.get('summary'): text_parts.append(prof['summary'])
                
                for job in career:
                    if job.get('title'): text_parts.append(f"Title: {job['title']}")
                    if job.get('description'): text_parts.append(job['description'])
                    
                profiles_text[cid] = "\n".join(text_parts)
                
                if len(profiles_text) == len(top_100_ids):
                    break

    # Add the text to the dataframe
    submission['application_text'] = submission['candidate_id'].map(profiles_text)
    
    # Save to new CSV
    output_file = 'top_100_profiles.csv'
    submission.to_csv(output_file, index=False, encoding='utf-8')
    print(f"Success! Saved top 100 with application text to {output_file}")

if __name__ == "__main__":
    main()
