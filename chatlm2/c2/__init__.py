"""ChatLM-2: one Kaggle session (2x T4) from Qwen3.5-0.8B to a finished, evaluated model.

Stages (run.py): replay answers + data mix -> SFT (LoRA, both GPUs) -> DPO -> benchmarks -> model card -> GGUF.
"""
