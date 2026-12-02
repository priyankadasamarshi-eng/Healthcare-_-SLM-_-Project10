import os, json, argparse, pandas as pd
from sklearn.model_selection import train_test_split

SYSTEM = (
    "You rewrite clinician-provided discharge instructions in simple language. "
    "Do not add medical facts, advice, diagnosis, or treatment. Preserve every "
    "number, dose, unit, route, frequency, warning, and follow-up instruction. "
    "If the source is ambiguous or incomplete, say clinician review is needed."
)

def make_record(source, target, language):
    prompt = f"Rewrite the following discharge instruction in simple {language}:\n{source}"
    answer = target.strip()
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer}
    ]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/mtsamples.csv")
    args = ap.parse_args()
    if not os.path.exists(args.csv):
        raise FileNotFoundError(
            f"{args.csv} not found. Add a permitted, de-identified annotation CSV "
            "with source_text and simple_english columns."
        )
    df = pd.read_csv(args.csv).fillna("")
    required = {"source_text", "simple_english"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")
    records = []
    for _, row in df.iterrows():
        src, eng = str(row.source_text).strip(), str(row.simple_english).strip()
        if src and eng:
            records.append(make_record(src, eng, "English"))
        hindi = str(row.get("simple_hindi", "")).strip()
        if src and hindi:
            records.append(make_record(src, hindi, "Hindi"))
    if len(records) < 10:
        print("WARNING: very few labelled examples; results will not be reliable.")
    train, test = train_test_split(records, test_size=0.2, random_state=42)
    train, valid = train_test_split(train, test_size=0.125, random_state=42)
    os.makedirs("data", exist_ok=True)
    for name, part in [("task2_train.jsonl", train), ("task2_valid.jsonl", valid),
                       ("task2_test.jsonl", test)]:
        with open("data/" + name, "w", encoding="utf-8") as f:
            for item in part:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(train)} train and {len(valid)} validation records.")

if __name__ == "__main__":
    main()
