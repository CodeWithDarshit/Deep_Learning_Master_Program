# Practicals — Hands-on Coding Workspace

This is the canonical folder for learner-run code in VS Code.

## Workflow for every lecture
1. Read the matching lesson under `lectures/day-NNN/`.
2. Open the matching folder under `practicals/day-NNN/`.
3. Run the Python file from the repository root.
4. Run the relevant tests.
5. Modify the code for the assignment and rerun tests.
6. Share complete terminal output or traceback for debugging.

## Commands
DAY 001:
```bash
python practicals/day-001/practical_001.py
python -m unittest tests.test_day_001 -v
```
DAY 002:
```bash
python practicals/day-002/perceptron_xor.py
python -m unittest tests.test_day_002 -v
```

A committed file is not automatically a tested file. Record learner-machine test results separately.
