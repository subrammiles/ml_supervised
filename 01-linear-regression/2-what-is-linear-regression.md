# What is linear regression?

It predicts a **number** by adding up the features, each multiplied by its own weight:

```
price = start + (weight1 x area) + (weight2 x rooms) + ...
```

**Training** means finding the start value and the weights that give the smallest errors on the examples. In the code they are `model.intercept_` and `model.coef_`.

# Words to know

| Word | Meaning |
|---|---|
| Coefficient | The weight of a feature: how much the answer changes when the feature goes up by 1 |
| Intercept | The start value, when all features are 0 |
| Residual | The error for one example: actual minus predicted |
| MAE | The average size of the errors, in the same unit as the answer |
| MSE | The average of the squared errors. Big errors count extra |
| R² | How much of the variation the model explains. 1 is perfect, 0 is no better than always guessing the average |

# When to use it

**Good for:** a first try on any number prediction, and when you must explain the result.
**Not good for:** curved relationships, because it can only draw straight lines. Extreme values can also pull the line away.
