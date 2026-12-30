# CIFAR-10 in Under 3 KB

This CIFAR-10 image classifier achieves **80.17% test accuracy** in just **2,838 compressed bytes**.

Found by GPT-6.3 Astra, Gemini 4 Neon, and Claude Opus 5.6.

| Classifier | Source bytes | Compressed bytes | Train (50,000) | Test (10,000) |
| --- | ---: | ---: | ---: | ---: |
| [`classifier.py`](classifier.py) | 3,802 | [2,838](classifier.py.compressed) | 81.96% (40,978) | **80.17%** (8,017) |
| [`classifier_small.py`](classifier_small.py) | 2,715 | [2,034](classifier_small.py.compressed) | 80.81% (40,407) | **78.46%** (7,846) |

## Evaluate

With NumPy and PyTorch installed, run either command. The evaluator downloads and verifies CIFAR-10 automatically.

```sh
python evaluate.py classifier.py
python evaluate.py classifier_small.py
```

Add `--split train` or `--split test` to evaluate one split.

## Decompress

Restore both LZMA1-compressed scripts in `restored/` using Python's standard library.

```sh
python decompress.py
```

## Citation

```bibtex
@misc{du2026cifar10,
  author = {Du, Zhehang},
  title  = {{CIFAR-10} in Under 3 {KB}},
  year   = {2026},
  url    = {https://github.com/zhehangdu/cifar10-3kb}
}
```
