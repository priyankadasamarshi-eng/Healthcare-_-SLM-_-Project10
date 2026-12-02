import os, json, argparse, pandas as pd, torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, TrainingArguments,
                          Trainer, DataCollatorForLanguageModeling, BitsAndBytesConfig)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from config import MODEL_NAME, OUTPUT_DIR, MAX_LENGTH, USE_4BIT

def load_records(task):
    if task == "abbreviation":
        df = pd.read_csv("data/medal_train.csv").fillna("")
        custom = "data/indian_abbrev_100.csv"
        if os.path.exists(custom):
            c = pd.read_csv(custom).fillna("")
            c = c[(c.context != "") & (c.abbreviation != "") & (c.gold_expansion != "")]
            if len(c):
                extra = pd.DataFrame({
                    "context": c.context, "abbreviation": c.abbreviation,
                    "gold": c.gold_expansion
                })
                df = pd.concat([df, extra], ignore_index=True)
        rows = []
        for _, r in df.iterrows():
            prompt = (f"Resolve the abbreviation '{r.abbreviation}' in this "
                      f"clinical context. Return only the expansion.\nContext: {r.context}")
            rows.append({"text": f"User: {prompt}\nAssistant: {r.gold}"})
        return rows
    rows = []
    with open("data/task2_train.jsonl", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            msgs = ex["messages"]
            rows.append({"text": "\n".join(x["role"] + ": " + x["content"] for x in msgs)})
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["abbreviation", "simplify"], required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch_size", type=int, default=1)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found. Select a GPU runtime.")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = None
    if USE_4BIT:
        quant = BitsAndBytesConfig(load_in_4bit=True,
                                   bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=quant, device_map="auto",
        torch_dtype=torch.float16 if not quant else None
    )
    if USE_4BIT:
        model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    ds = Dataset.from_list(load_records(args.task))
    def tokenize(batch):
        out = tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)
        out["labels"] = out["input_ids"].copy()
        return out
    token_ds = ds.map(tokenize, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    outdir = os.path.join(OUTPUT_DIR, args.task)
    training_args = TrainingArguments(
        output_dir=outdir, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=8, learning_rate=2e-4,
        fp16=True, logging_steps=20, save_strategy="epoch",
        report_to="none", optim="paged_adamw_8bit" if USE_4BIT else "adamw_torch",
        gradient_checkpointing=True
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=token_ds,
                      data_collator=collator)
    trainer.train()
    model.save_pretrained(outdir)
    tokenizer.save_pretrained(outdir)
    print("Saved adapter to", outdir)

if __name__ == "__main__":
    main()
