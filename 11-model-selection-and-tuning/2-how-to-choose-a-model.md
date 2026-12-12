# The steps

1. **Keep a test set aside.** Don't touch it until the end.
2. **Start with a baseline**, such as always giving the most common answer. Every real model must beat it.
3. **Compare models with cross-validation** on the training data.
4. **Tune** the settings of the best ones.
5. **Check once** on the test set.

# What is cross-validation?

The training data is cut into 5 parts. The model trains on 4 and is checked on the 5th. This repeats 5 times, so each part is used for checking once. The average of 5 scores is more reliable than one score.

# What is tuning?

Some numbers are learned from data, such as the weights. Others you choose yourself, such as the depth of a tree. These are called **hyperparameters**.

| Method | How it searches |
|---|---|
| `GridSearchCV` | Tries every combination. Slow when there are many |
| `RandomizedSearchCV` | Tries a fixed number of random combinations |

# Why only once on the test set?

If you check many models on the test set and keep the best, you are choosing the luckiest one. The score is then too good to be true.
