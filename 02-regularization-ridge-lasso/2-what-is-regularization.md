# What is regularization?

It is a penalty for large weights. The model now has two goals:

```
small errors  +  small weights
```

A weight is only allowed to be big if it really helps. This keeps the model simpler.

# Two kinds

| | Ridge | Lasso |
|---|---|---|
| What it does to weights | Makes them smaller | Makes them smaller, and can make some exactly 0 |
| Features kept | All of them | Only some |
| Good when | Many features each help a little | Only a few features matter |

# alpha: how strong is the penalty?

| alpha | Result |
|---|---|
| Very small | Almost the same as plain linear regression. It can overfit |
| Just right | Best on new data |
| Too big | The model is too simple and misses real patterns (underfitting) |

Scale the features first (`StandardScaler`). Otherwise the penalty is unfair to features measured in small units.
