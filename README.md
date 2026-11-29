# Portfolio Analysis (MPT)

## Structure
```
.
├── app.py                  # your existing app
├── requirements.txt        # your existing file (+ see requirements_additions.txt)
├── mpt_analysis.py         # Modern Portfolio Theory module
└── data/
    └── portfolio.csv       # your holdings: edit this, not the code
```

## Run
```bash
pip install -r requirements.txt
python mpt_analysis.py --years 5 --rf 0.04 --max-weight 0.30 --save
```

## Use in app.py
```python
from mpt_analysis import run_analysis, plot_results
res = run_analysis(years=5, rf=0.04, max_weight=0.30)
res["summary"]; res["weights"]; plot_results(res)
```

## Updating the portfolio
Edit `data/portfolio.csv` (columns: ticker, company, shares, purchase_price, current_price).
Weights are computed from shares x current_price.
