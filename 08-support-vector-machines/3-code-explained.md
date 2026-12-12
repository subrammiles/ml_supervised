# svm.py

**Data:** 500 points in two half-moon shapes that curl around each other. 350 for training and 150 for testing.

# 1. Straight line or curve?

| Kernel | Test accuracy |
|---|---|
| linear | 0.827 |
| rbf | **0.907** |

A straight line can't follow the half-moons, so the curve is better.

# 2. C and gamma

A few of the 9 combinations the program tries:

| C | gamma | Train | Test | What happened |
|---|---|---|---|---|
| 0.1 | 50 | 0.526 | 0.440 | Useless, about the same as guessing |
| 1 | 1 | 0.946 | 0.920 | Good |
| 100 | 1 | 0.946 | 0.940 | Good |
| 100 | 50 | 1.000 | 0.867 | Memorised the training data |

# 3. Let the computer choose

`GridSearchCV` tries 16 combinations using only the training data. It chose `C=10` and `gamma=1`, with a test accuracy of 0.940.

# 4. How sure is it?

An SVM gives a score, not a probability. The sign says which side of the border, and a bigger number means further from it. `CalibratedClassifierCV` turns the scores into probabilities.

# Try it yourself

Which row in the table shows overfitting, and how can you tell?

<details><summary>Answer</summary>

C=100 and gamma=50. It is perfect on the training data (1.000) but clearly worse on the test data (0.867).
</details>
