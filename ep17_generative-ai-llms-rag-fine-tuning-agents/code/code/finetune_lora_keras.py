import keras
import numpy as np
import keras_hub
from pitch_data import pitch_examples

keras.utils.set_random_seed(42)
lm = keras_hub.models.QwenCausalLM.from_preset("hf://Qwen/Qwen2.5-0.5B-Instruct")
lm.preprocessor.sequence_length = 160
train, test = pitch_examples()

def chat(prompt):
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

lm.backbone.enable_lora(rank=8)                   # freeze W, add A and B
train_n = sum(int(np.prod(w.shape)) for w in lm.backbone.trainable_weights)
print(f"Trainable: {train_n:,} of {lm.backbone.count_params():,}")

lm.compile(optimizer=keras.optimizers.AdamW(2e-4),
           loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
           sampler="greedy")
data = [chat(p) + a + "<|im_end|>" for p, a in train]          # full chat strings
hist = lm.fit(x=data, batch_size=8, epochs=2, verbose=0)
for e, loss in enumerate(hist.history["loss"], 1):
    print(f"epoch {e}  loss {loss:.3f}")

out = lm.generate(chat(test[0][0]), max_length=200, stop_token_ids=[lm.preprocessor.tokenizer.token_to_id("<|im_end|>")])
print("AFTER: ", out.split("assistant\n")[-1].replace("<|im_end|>", "").strip().replace("\n", " / "))
lm.backbone.save_lora_weights("models/assistant_lora_keras.lora.h5")
