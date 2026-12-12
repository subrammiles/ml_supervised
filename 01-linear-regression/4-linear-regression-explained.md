# linear_regression_explained.py: what is each feature worth?

**Data:** 300 made-up houses. 225 for training and 75 for testing.
**Features (X):** area, rooms, age and location (city, suburb, rural).

We made the prices with a known formula plus some randomness, so we can check if the model finds it.

# Location is text, so it is turned into numbers

`OneHotEncoder` makes a yes/no column for each location. One of them (city) is left out, and the others are compared with it.

# What it learned

| Feature | Learned | True value | Meaning |
|---|---|---|---|
| Area | +147 | +150 | Each extra sq ft adds about 147 |
| Rooms | +9,406 | +10,000 | Each extra room adds about 9,400 |
| Age | -1,654 | -1,500 | Each year takes off about 1,650 |
| Suburb | -55,535 | -50,000 | Cheaper than the same house in the city |
| Rural | -77,371 | -80,000 | Much cheaper than the same house in the city |

The model never saw the true values. It found numbers close to them from the examples.

# How good is it?

```
Test R^2: 0.977
Test MAE: 19,021
```

It explains about 98% of the price differences, and is wrong by about 19,000 on average.

# Try it yourself

The program prints the price of the same 2,000 sq ft house in two places: suburb 393,332 and city 448,867. What is the difference, and where have you seen that number?

<details><summary>Answer</summary>

55,535. It is the learned value for "suburb" in the table above.
</details>
