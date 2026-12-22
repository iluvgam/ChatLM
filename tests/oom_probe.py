"""Runs the SFT stage with a simulated GPU memory failure in its warm-up.

Used by tests/two_process_test.py to check that such a failure is reported the way the
pipeline expects (a file named <out dir>.oom next to the output folder) instead of being lost.
"""
import sys

import torch

import training.sft as sft


class ExplodingTrainer:
    """Stands in for transformers.Trainer and blows up at the first step."""

    def __init__(self, *args, **kwargs):
        pass

    def train(self, *args, **kwargs):
        raise torch.OutOfMemoryError("simulated: out of GPU memory")


if __name__ == "__main__":
    sft.Trainer = ExplodingTrainer
    sys.exit(sft.main())
