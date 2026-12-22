"""Creates a tiny SmolLM2-shaped model (same tokenizer) for local smoke tests."""
import sys
from pathlib import Path

from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM2-360M-Instruct')
cfg = LlamaConfig(
    vocab_size=49152, hidden_size=96, intermediate_size=256, num_hidden_layers=4,
    num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=8192, rope_theta=100000,
    tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=2, rms_norm_eps=1e-5)
model = LlamaForCausalLM(cfg)
model.save_pretrained(out)
tok.save_pretrained(out)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters -> {out}")
