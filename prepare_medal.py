import argparse, os, re, json
from datasets import load_dataset
from sklearn.model_selection import train_test_split

def get_abbrev(text, location):
    # MeDAL versions may encode location as integer or list; inspect actual rows.
    if isinstance(location, list) and location:
        location = location[0]
    if isinstance(location, int) and 0 <= location < len(text):
        # Many releases use a character offset. Find the token at that offset.
        m = re.search(r"[A-Za-z0-9]+", text[location:])
        return m.group(0) if m else ""
    return ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_rows", type=int, default=20000)
    ap.add_argument("--dataset", default="McGill-NLP/medal")
    args = ap.parse_args()
    os.makedirs("data", exist_ok=True)
    print("Loading MeDAL. Review the dataset card and terms before use.")
    ds = load_dataset(args.dataset, split="train", trust_remote_code=True)
    print("Columns:", ds.column_names)
    print("Example:", ds[0])
    rows = []
    for ex in ds.select(range(min(args.max_rows, len(ds)))):
        text = ex.get("text", "")
        loc = ex.get("location", [])
        labels = ex.get("label", [])
        if not isinstance(text, str) or not text.strip():
            continue
        # Keep only records with an explicit gold label. Dataset releases can
        # encode labels differently; inspect Example above and adjust if needed.
        if isinstance(labels, list):
            gold = labels[0] if labels else ""
        else:
            gold = labels
        abbr = get_abbrev(text, loc)
        if isinstance(gold, str) and gold.strip() and abbr:
            rows.append({"context": text, "abbreviation": abbr, "gold": gold.strip()})
    if not rows:
        raise RuntimeError(
            "No usable rows mapped. Inspect the printed example and update "
            "get_abbrev()/label extraction for this dataset version."
        )
    import pandas as pd
    df = pd.DataFrame(rows).drop_duplicates()
    train, test = train_test_split(df, test_size=0.1, random_state=42)
    train.to_csv("data/medal_train.csv", index=False)
    test.to_csv("data/medal_test.csv", index=False)
    print(f"Saved {len(train)} train and {len(test)} test examples.")

if __name__ == "__main__":
    main()
