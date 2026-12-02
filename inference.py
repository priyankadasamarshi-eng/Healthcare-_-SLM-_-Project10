import re, argparse, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from config import MODEL_NAME

REFUSAL = ("I cannot provide diagnosis or treatment advice. Please contact "
           "a qualified healthcare professional.")

def protected_numbers(text):
    return re.findall(r"\d+(?:\.\d+)?", text)

def run(task, text, language="English"):
    # Refuse clinical decision requests; this is a conservative keyword screen,
    # not a substitute for robust policy testing.
    decision_terms = ["what medicine should", "what should i take",
                      "diagnose", "which treatment", "change my dose"]
    if any(x in text.lower() for x in decision_terms):
        return REFUSAL
    adapter = f"outputs/{task}"
    tok = AutoTokenizer.from_pretrained(adapter if task in ["abbreviation","simplify"] else MODEL_NAME)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, device_map="auto", torch_dtype="auto")
    model = PeftModel.from_pretrained(base, adapter)
    if task == "abbreviation":
        prompt = ("Resolve the abbreviation using context. Return only its "
                  f"expansion.\n{text}\nExpansion:")
    else:
        prompt = (f"Rewrite in simple {language}. Do not add facts. Preserve "
                  "all clinical instructions, numbers, doses, units, routes "
                  f"and frequencies exactly.\n{text}\nRewrite:")
    inp = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=220, do_sample=False)
    answer = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
    if protected_numbers(text) != protected_numbers(answer):
        return ("SAFETY REVIEW REQUIRED: the generated text did not preserve "
                "all numeric values. Do not use this output. Original: " + text)
    return answer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["abbreviation","simplify"], required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--language", default="English")
    a = ap.parse_args()
    print(run(a.task, a.text, a.language))
