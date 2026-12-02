import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import MODEL_NAME

def main():
    print("Machine:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, device_map="auto", torch_dtype="auto")
    prompt = "Explain this discharge instruction in simple language: Take medicine as prescribed."
    x = tok(prompt, return_tensors="pt").to(model.device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        y = model.generate(**x, max_new_tokens=100, do_sample=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"Peak allocated GPU memory: {peak:.3f} GiB")
    elapsed = time.time() - start
    new_tokens = y.shape[1] - x.input_ids.shape[1]
    print(f"Generation time: {elapsed:.3f}s")
    print(f"Generated tokens: {new_tokens}")
    print(f"Tokens/second: {new_tokens/max(elapsed,1e-9):.2f}")
    print("For CPU throughput, load on CPU and repeat; record CPU model/RAM.")

if __name__ == "__main__":
    main()
