# fuzzy_cvrisk

A Mamdani fuzzy system that estimates cardiometabolic risk in children from five simple measurements and returns a risk score from 0 to 100 with a risk class and a short prevention tip.

Inputs: BMI-for-age percentile, waist-to-height ratio (WHtR), systolic BP, diastolic BP, and lifestyle score.

## Project layout

- `db/database.json` — variables, terms, membership functions and parameters (DB)
- `kb/rules.txt` — IF-THEN rules (KB)
- `fcr/` — fuzzy sets and membership functions, set operations/relations, fuzzy numbers, linguistic hedges, DB/KB loaders, Mamdani and Sugeno engines, evaluation metrics, interval type-2 demo and plots
- `scripts/demo.py` — runs the full system on three sample children
- `tests/test_system.py` — automated tests (16 tests)
- `fuzzy_cvrisk.ipynb` — full lecture-aligned walkthrough with code, outputs, plots and documentation

The notebook follows the course sequence: fuzzy sets and membership functions (Lecture 2), set properties and operations (Lecture 3), fuzzy relations and composition (Lecture 4), fuzzy graphs (Lecture 5), fuzzy numbers (Lecture 6), rules and reasoning (Lecture 7), fuzzy inference systems (Lecture 8), and design/evaluation plus type-2 fuzzy logic (Lecture 10).

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

python -m pytest -q            # run the tests
python -m scripts.demo         # demo + figures/
```

Open `fuzzy_cvrisk.ipynb` to see the full explanation and results.

## Note

This is a decision-support prototype, not a diagnostic tool. The initial membership parameters and rules are a draft and still need review against clinical guidelines and data. The evaluation section in the notebook uses a small synthetic teaching set; real evaluation with NHANES is still on the roadmap.
