import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

cars = pd.read_csv("used_car_sales.csv")
lots = pd.read_csv("auction_lots.csv")

print(f"used_car_sales.csv rows: {len(cars)}")
print(f"auction_lots.csv rows: {len(lots)}")

train = cars.sample(frac=0.70, random_state=42)
test = cars.drop(train.index)

print(f"Training rows: {len(train)}")
print(f"Test rows: {len(test)}")
print(f"Average Sale_Price of training cars: {train['Sale_Price'].mean()}")

formula = (
    'Sale_Price ~ Mileage_K + Age_Years + Horsepower'
    ' + C(Accident, Treatment(reference="no")) + Num_Owners'
)
full_model = smf.ols(formula, data=train).fit()
print(full_model.summary())

v1 = full_model
train_mean = train["Sale_Price"].mean()
y_test = test["Sale_Price"]
v1_pred = v1.predict(test)
baseline_pred = np.full(len(test), train_mean)

sst = ((y_test - y_test.mean()) ** 2).sum()


def test_r2_rmse(y_true, y_pred):
    residuals = y_true - y_pred
    sse = (residuals ** 2).sum()
    r2 = 1 - sse / sst
    rmse = np.sqrt((residuals ** 2).mean())
    return r2, rmse


v1_r2, v1_rmse = test_r2_rmse(y_test, v1_pred)
baseline_r2, baseline_rmse = test_r2_rmse(y_test, baseline_pred)

print(f"v1 test R²: {v1_r2:.4f}")
print(f"v1 test RMSE: ${v1_rmse:,.2f}")
print(f"baseline test R²: {baseline_r2:.4f}")
print(f"baseline test RMSE: ${baseline_rmse:,.2f}")

fig, ax = plt.subplots()
ax.scatter(y_test, v1_pred, label="v1", marker="o")
ax.scatter(y_test, baseline_pred, label="baseline", marker="s")
low = min(y_test.min(), v1_pred.min(), baseline_pred.min())
high = max(y_test.max(), v1_pred.max(), baseline_pred.max())
ax.plot([low, high], [low, high], linestyle="--", color="gray", label="perfect predictions")
ax.set_xlabel("Actual Sale_Price")
ax.set_ylabel("Predicted Sale_Price")
ax.legend()
fig.tight_layout()
fig.savefig("test_predicted_vs_actual.png")
plt.close(fig)

HOLDING_COST = 1500


def buy_if_predicted_above_cost(predicted_retail, auction_price):
    return predicted_retail > auction_price + HOLDING_COST


def v1_buy_or_pass(mileage_k, age_years, horsepower, accident, num_owners, auction_price):
    car = pd.DataFrame(
        [
            {
                "Mileage_K": mileage_k,
                "Age_Years": age_years,
                "Horsepower": horsepower,
                "Accident": accident,
                "Num_Owners": num_owners,
            }
        ]
    )
    predicted_retail = float(v1.predict(car).iloc[0])
    return buy_if_predicted_above_cost(predicted_retail, auction_price)


def rule_results(bought):
    bought = np.asarray(bought, dtype=bool)
    profit = np.where(
        bought,
        lots["Later_Sale_Price"] - lots["Auction_Price"] - HOLDING_COST,
        0,
    )
    return {
        "cars_bought": int(bought.sum()),
        "cars_bought_at_a_loss": int((bought & (profit < 0)).sum()),
        "total_profit": float(profit.sum()),
    }


v1_bought = [
    v1_buy_or_pass(
        row.Mileage_K,
        row.Age_Years,
        row.Horsepower,
        row.Accident,
        row.Num_Owners,
        row.Auction_Price,
    )
    for row in lots.itertuples(index=False)
]
baseline_bought = [
    buy_if_predicted_above_cost(train_mean, row.Auction_Price)
    for row in lots.itertuples(index=False)
]

v1_results = rule_results(v1_bought)
baseline_results = rule_results(baseline_bought)

print()
print(f"{'':<28}{'v1':>14}{'baseline':>14}")
print(
    f"{'cars bought':<28}"
    f"{v1_results['cars_bought']:>14}"
    f"{baseline_results['cars_bought']:>14}"
)
print(
    f"{'cars bought at a loss':<28}"
    f"{v1_results['cars_bought_at_a_loss']:>14}"
    f"{baseline_results['cars_bought_at_a_loss']:>14}"
)
print(
    f"{'total profit':<28}"
    f"{v1_results['total_profit']:>14,.2f}"
    f"{baseline_results['total_profit']:>14,.2f}"
)
print(
    "v1 profit minus baseline profit: "
    f"${v1_results['total_profit'] - baseline_results['total_profit']:,.2f}"
)
