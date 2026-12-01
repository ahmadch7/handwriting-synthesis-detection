# Lazy exports: `import hwsd.detector.infer` must work without torch installed
# (the pip / Claude-skill install runs on onnxruntime only).
__all__ = ["HandwritingDataset", "build_detector"]


def __getattr__(name):
    if name == "HandwritingDataset":
        from .dataset import HandwritingDataset
        return HandwritingDataset
    if name == "build_detector":
        from .model import build_detector
        return build_detector
    raise AttributeError(name)
