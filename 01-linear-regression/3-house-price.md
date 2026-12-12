# houseprice.py: a first model

**Features (X):** area in square feet and number of rooms.
**Label (y):** price.
**Data:** 7 made-up houses.

# The steps

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)   # 1. split
model = LinearRegression()
model.fit(X_train, y_train)      # 2. train
y_pred = model.predict(X_test)   # 3. predict
mse = mean_squared_error(y_test, y_pred)   # 4. check
```

1. **Split:** 5 houses for training and 2 kept aside for testing. Testing on houses the model has never seen shows if it really learned.
2. **Train:** find the best weights from the 5 houses.
3. **Predict:** estimate the 2 test houses.
4. **Check:** compare with the real prices. Lower MSE is better.

The program then opens a chart of area against price. Blue dots are the real prices and the red line is the prediction. Close the window to finish.

# Output

| Test house | Predicted | Actual | Error |
|---|---|---|---|
| 1500 sq ft, 3 rooms | 505,668 | 400,000 | 105,668 too high |
| 1800 sq ft, 4 rooms | 561,943 | 500,000 | 61,943 too high |

The MSE is about 7,501,352,260. It looks huge because the errors are squared. Its square root is about 86,600, which is easier to understand as a typical error.

# Why is it not very good?

There are only 5 training houses, and the 2 test houses are the smallest ones. The model never saw a house under 2,400 sq ft, so it had to guess outside what it knows. Two test houses are also too few to judge a model.

The next program fixes this with 300 houses.
