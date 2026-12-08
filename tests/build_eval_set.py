from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent      # the mini-RAG folder
SOURCE = ROOT / "data" / "qa_test.parquet"          # local test split
OUTPUT = ROOT / "data" / "eval_set.csv"

df = pd.read_parquet(SOURCE).reset_index()
sample = df.sample(n=50, random_state=42)  # fixed seed: same 50 questions every time
sample[["id", "question", "answer"]].to_csv(OUTPUT, index=False)
print(f"Saved {len(sample)} of {len(df)} questions to {OUTPUT}")