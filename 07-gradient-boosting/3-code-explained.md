# gradient_boosting.py

# 1. Boosting by hand

**Data:** 442 diabetes patients. The answer is a number: how far the disease has progressed after one year.

The main line adds a small part of each new tree:

```python
pred_train += learning_rate * small_tree.predict(X_train)
```

RMSE is the typical error. Lower is better.

| Trees | Error on training data | Error on test data |
|---|---|---|
| 1 | 75.3 | 67.9 |
| 10 | 57.6 | 58.6 |
| **50** | 44.3 | **58.1** |
| 100 | 39.3 | 59.0 |
| 200 | 32.3 | 61.2 |

The training error keeps falling. The test error gets worse after about 50 trees. That is overfitting.

# 2. The ready-made version

`HistGradientBoostingClassifier` stops by itself, using early stopping. It was allowed 500 trees and stopped after 98.

| Model | Test accuracy |
|---|---|
| Gradient boosting | 0.935 |
| Random forest | 0.929 |

The difference is small. 5% of the values in this data are missing, and the boosting model can handle that without any extra work.

# 3. Learning rate

| Learning rate | Trees used | Test accuracy |
|---|---|---|
| 0.3 | 40 | 0.938 |
| 0.1 | 98 | 0.935 |
| 0.03 | 294 | 0.943 |

Smaller steps need more trees. Here the accuracy is almost the same for all three.

# Try it yourself

In part 1, how do you know that 200 trees is too many, if you only look at the training error?

<details><summary>Answer</summary>

You can't. The training error is lowest at 200 trees, so it looks best. Only data the model hasn't seen shows the problem.
</details>
