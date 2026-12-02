import os, re, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
from config import MODEL_NAME

def normalize(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()

def rule_baseline(row):
    # Deliberately simple baseline: exact abbreviation dictionary only.
    # Expand this only with sourced, context-appropriate rules.
    rules = {"DM2": "type 2 diabetes mellitus", "SOB": "shortness of breath"}
    return rules.get(str(row.abbreviation).upper(), "")

def main():
    path = "data/medal_test.csv"
    if not os.path.exists(path):
        raise FileNotFoundError("Run prepare_medal.py first.")
    df = pd.read_csv(path).fillna("")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, device_map="auto", torch_dtype="auto")
    adapter = "outputs/abbreviation"
    model = PeftModel.from_pretrained(base, adapter) if os.path.exists(adapter) else base
    preds, rules = [], []
    for _, r in df.iterrows():
        prompt = (f"Resolve '{r.abbreviation}' in this clinical context. "
                  f"Return only the expansion.\nContext: {r.context}\nAnswer:")
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
        pred = tok.decode(out[0][inputs.input_ids.shape[1]:],
                          skip_special_tokens=True).splitlines()[0]
        preds.append(pred.strip())
        rules.append(rule_baseline(r))
    gold = df.gold.astype(str).tolist()
    acc = sum(normalize(p) == normalize(g) for p,g in zip(preds,gold)) / max(1,len(gold))
    rule_acc = sum(normalize(p) == normalize(g) for p,g in zip(rules,gold)) / max(1,len(gold))
    df["prediction"] = preds
    df["rule_prediction"] = rules
    df.to_csv("outputs/abbreviation_predictions.csv", index=False)
    print(f"Model exact-match accuracy: {acc:.4f}")
    print(f"Rule baseline exact-match accuracy: {rule_acc:.4f}")
    print("Report this separately for MeDAL and your Indian 100-item test set.")

if __name__ == "__main__":
    main()
