# DAY 002 Practical — Perceptron and XOR

Requirements: Python 3.10+ recommended; no third-party packages.

Run from repository root:
```bash
python practicals/day-002/perceptron_xor.py
```

Run tests:
```bash
python -m unittest tests.test_day_002 -v
```

Expected behavior:
- A single-layer perceptron learns AND (4/4).
- A single linear threshold unit cannot represent XOR (less than 4/4).

Experiments:
1. Change learning rate and observe parameters.
2. Change epochs.
3. Explain why more epochs cannot overcome XOR's linear-separability limitation.
4. Record changes, outputs, and interpretation in your research notebook.

Do not report a successful run until you have executed it locally.
