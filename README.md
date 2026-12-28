# fuzzy_cvrisk

A Mamdani fuzzy system that estimates cardiometabolic risk in children from five simple measurements and returns a risk score from 0 to 100 with a risk class and a short prevention tip.

Inputs: BMI-for-age percentile, waist-to-height ratio (WHtR), systolic BP, diastolic BP, and lifestyle score.

## Project layout

- `db/database.json` — variables, terms, membership functions and parameters (DB)
- `kb/rules.txt` — IF-THEN rules (KB)
- `fcr/` — membership functions, fuzzy sets, DB/KB loaders, Mamdani engine and plots
- `scripts/demo.py` — runs the full system on three sample children
- `tests/test_system.py` — automated tests
- `fuzzy_cvrisk.ipynb` — full walkthrough with code, outputs, plots and documentation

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

This is a decision-support prototype, not a diagnostic tool. The initial membership parameters and rules are a draft and still need review against clinical guidelines and data.
