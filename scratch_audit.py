import pandas as pd
import numpy as np

def audit():
    df = pd.read_csv('data/raw/mental_health.csv')
    print("Class Distribution:")
    print(df['label'].value_counts())
    
    # Audit representation
    keywords = {
        'suicidal intent': ['suicid', 'kill my', 'end my life', 'want to die', 'jump from', 'disappear'],
        'hopelessness': ['hopeless', 'pointless', 'meaningless', 'give up', 'no future', 'no point'],
        'depression': ['depress', 'empty', 'sad', 'crying', 'miserable'],
        'anxiety': ['anxi', 'panic', 'nervous', 'scared', 'terrified', 'overwhelm'],
        'stress': ['stress', 'burnout', 'exhaust', 'tired', 'workload']
    }
    
    for category, words in keywords.items():
        pattern = '|'.join(words)
        count = df['text'].str.contains(pattern, case=False, na=False).sum()
        print(f"{category} examples: {count} ({(count/len(df))*100:.2f}%)")

if __name__ == '__main__':
    audit()
