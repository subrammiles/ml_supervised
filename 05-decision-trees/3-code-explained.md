# decision_tree.py

# 1. Rules for the iris flowers

```
|--- petal width (cm) <= 0.80
|   |--- class: 0
|--- petal width (cm) >  0.80
|   |--- petal width (cm) <= 1.75
|   |   |--- class: 1
|   |--- petal width (cm) >  1.75
|   |   |--- class: 2
```

0 is setosa, 1 is versicolor and 2 is virginica. With only two questions about petal width, it is right for 95.6% of the test flowers. It didn't need the other three measurements.

# 2. How deep should the tree be?

This part uses made-up data where 15% of the labels are wrong on purpose.

| Max depth | Train accuracy | Test accuracy |
|---|---|---|
| 1 | 0.557 | 0.480 |
| **3** | 0.837 | **0.860** |
| 5 | 0.877 | 0.760 |
| 10 | 0.987 | 0.740 |
| No limit | 1.000 | 0.730 |

Deeper trees always look better on the training data. On new data, depth 3 is best. The unlimited tree learned even the wrong labels by heart.

# 3. Trees can predict numbers too

A small tree learns the traffic for each hour of the day. It can only give a few different answers, so the result looks like steps: 3 at night, 64 in the daytime, 19 in the late evening.

# Try it yourself

The Gini impurity is 1 minus the sum of each share squared. What is it for a group of A, B, C?

<details><summary>Answer</summary>

Each share is 1/3. So 1 - (1/9 + 1/9 + 1/9) = 0.667. With three kinds mixed equally, it is more mixed than A, A, B, B.
</details>
