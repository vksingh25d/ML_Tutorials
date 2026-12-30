import torch
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig

# How much memory do the frozen base weights need?
print(f"{'Model':22s} {'params':>7s} {'fp16':>8s} {'8-bit':>8s} {'4-bit':>8s}")
for name in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]:
    with torch.device("meta"):                      # count params without loading weights
        n = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name)).num_parameters()
    gb = [n * bits / 8 / 1e9 for bits in (16, 8, 4)]
    print(f"{name.split('/')[1][:22]:22s} {n / 1e9:6.2f}B {gb[0]:6.1f}GB {gb[1]:6.1f}GB {gb[2]:6.1f}GB")

# QLoRA = 4-bit NF4 frozen base + LoRA adapters trained in 16-bit
qlora = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
if torch.cuda.is_available():
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", quantization_config=qlora)
else:
    print("\nNo GPU on this laptop: QLoRA config ready, 4-bit NF4 + double quant")
