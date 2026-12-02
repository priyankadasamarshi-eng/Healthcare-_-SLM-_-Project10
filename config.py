MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE_BASELINE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
OUTPUT_DIR = "outputs"
DATA_DIR = "data"
MAX_LENGTH = 512
MAX_NEW_TOKENS = 256
SEED = 42

# Start with ordinary LoRA on a GPU that supports it.
# Set USE_4BIT=True only in a CUDA environment with bitsandbytes installed.
USE_4BIT = True
