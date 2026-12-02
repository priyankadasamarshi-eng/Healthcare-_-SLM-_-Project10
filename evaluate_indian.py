import os, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from config import MODEL_NAME
from evaluate_abbrev import normalize

def main():
    path = "data/indian_abbrev_100.csv"
    df = pd.read_csv(path).fillna("")
    df = df[(df.context != "") & (df.abbreviation != "") & (df.gold_expansion != "")]
    if len(df) == 0:
        raise RuntimeError("Fill and review the 100-row annotation CSV first.")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto", torch_dtype="auto")
    model = PeftModel.from_pretrained(base, "outputs/abbreviation")
    preds=[]
    for _,r in df.iterrows():
        prompt=(f"Resolve '{r.abbreviation}' in this clinical context. "
                f"Return only the expansion.\\nContext: {r.context}\\nAnswer:")
        inp=tok(prompt,return_tensors="pt").to(model.device)
        with torch.no_grad(): out=model.generate(**inp,max_new_tokens=40,do_sample=False)
        preds.append(tok.decode(out[0][inp.input_ids.shape[1]:],skip_special_tokens=True).strip())
    acc=sum(normalize(p)==normalize(g) for p,g in zip(preds,df.gold_expansion))/len(df)
    df["prediction"]=preds
    df.to_csv("outputs/indian_abbrev_predictions.csv",index=False)
    print(f"Indian custom-set exact-match accuracy: {acc:.4f} ({len(df)} items)")
if __name__=="__main__": main()
