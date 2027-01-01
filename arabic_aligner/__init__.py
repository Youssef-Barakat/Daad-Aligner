"""Arabic forced aligner: audio and its transcript in, a start and end time for every word out."""
from .align import Word, to_json, to_srt, to_textgrid
from .neural import REPO, NeuralAligner

__all__ = ["NeuralAligner", "Word", "load_aligner", "to_json", "to_srt", "to_textgrid"]


def load_aligner(model=REPO, device=None):
    """model: a local model.safetensors; by default it is downloaded from Hugging Face."""
    return NeuralAligner(model, device)
