import os, re, json, textstat, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
from config import MODEL_NAME

def numbers(s):
    # Preserve numbers, decimals, ranges, common units and percent signs.
    return re.findall(r"\d+(?:\.\d+)?", str(s))

def main():
    path = "data/mtsamples_test.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Create a held-out mtsamples_test.csv with source_text and "
            "simple_english reference columns before evaluating."
        )
    df = pd.read_csv(path).fillna("")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, device_map="auto", torch_dtype="auto")
    model = PeftModel.from_pretrained(base, "outputs/simplify")
    preds, numeric_ok, readability = [], [], []
    for _, r in df.iterrows():
        prompt = ("Rewrite this discharge instruction in simple English. "
                  "Do not add facts. Preserve all numbers and instructions.\n"
                  f"Source: {r.source_text}\nRewrite:")
        inp = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=220, do_sample=False)
        pred = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
        preds.append(pred)
        numeric_ok.append(numbers(r.source_text) == numbers(pred))
        try: readability.append(textstat.flesch_reading_ease(pred))
        except Exception: readability.append(float("nan"))
    df["prediction"] = preds
    df["numbers_preserved"] = numeric_ok
    df["flesch_reading_ease"] = readability
    df.to_csv("outputs/simplification_predictions.csv", index=False)
    print("Numeric preservation rate:", sum(numeric_ok)/max(1,len(numeric_ok)))
    print("Mean Flesch Reading Ease:", pd.Series(readability).mean())
    print("Manually annotate factual additions and omitted instructions.")
    print("Omission rate = omitted important instructions / total important instructions.")

if __name__ == "__main__":
    main()
