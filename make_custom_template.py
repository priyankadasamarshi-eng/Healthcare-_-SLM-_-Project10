import pandas as pd, os
os.makedirs("data", exist_ok=True)
columns = ["context", "abbreviation", "candidate_expansions", "gold_expansion",
           "source_or_reference", "reviewer_notes", "synthetic_or_public"]
df = pd.DataFrame([{c: "" for c in columns} for _ in range(100)])
df.to_csv("data/indian_abbrev_100.csv", index=False)
print("Created data/indian_abbrev_100.csv with 100 blank rows.")
print("Fill and clinically review all rows. Do not guess ambiguous abbreviations.")
