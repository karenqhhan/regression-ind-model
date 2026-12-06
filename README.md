# Used-car price regression

This folder fits a multiple linear regression on historical used-car sales and compares it with a training-mean baseline, first on a held-out test set and then as a buy-or-pass rule on auction lots.

## Data

`used_car_sales.csv` has 240 historical sales. Each row is one car: `Sale_Price`, `Mileage_K`, `Age_Years`, `Horsepower`, `Accident` (`yes` or `no`), and `Num_Owners`.

`auction_lots.csv` has 40 auction lots. Each row has the same five car features, plus `Lot`, `Auction_Price`, and `Later_Sale_Price` (the retail price the car later sold for).

## Setup

From this folder, with Python 3.14:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

```bash
python regression.py
```

The script prints:

- Row counts for both CSVs, the 70/30 training and test split (`random_state=42`), and the training average `Sale_Price`
- The training OLS summary for `Sale_Price ~ Mileage_K + Age_Years + Horsepower + C(Accident, Treatment(reference="no")) + Num_Owners`
- Test R² and RMSE for the fitted model (v1) and for a baseline that predicts the training average price for every test car
- Auction results on all 40 lots: cars bought, cars bought at a loss, and total profit for each rule, plus v1 profit minus baseline profit

It also writes `test_predicted_vs_actual.png` (actual price on the x-axis, predicted price on the y-axis).
