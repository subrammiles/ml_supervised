# knn.py

# 1. KNN by hand

6 points: three "A" near (1, 1) and three "B" near (6, 6). Where does (5, 5) belong?

```
Distances: [5.66 5.   5.   1.41 2.24 2.24]
3 nearest labels: ['B' 'B' 'B'] -> vote: B
```

The three smallest distances are all B, so the answer is B.

# 2. Why scaling matters

The data is 178 wines with 13 measurements. One of them, proline, goes from 278 to 1680. Another, hue, only goes from 0.5 to 1.7.

| | Accuracy |
|---|---|
| Without scaling | 0.691 |
| With scaling | **0.949** |

Without scaling, proline decides almost everything and hue is ignored. `StandardScaler` puts them on the same scale.

# 3. Choosing k

| k | Accuracy |
|---|---|
| 1 | 0.950 |
| 3 | 0.944 |
| 5 | 0.949 |
| 11 | 0.955 |
| 25 | 0.961 |
| 51 | 0.961 |

For this data, k makes little difference. The wines form clear groups. Other data can be much more sensitive.

# 4. KNN for numbers

To guess the rent of a 90 m² flat, it takes the 2 nearest sizes, 80 m² (1200) and 100 m² (1500), and gives their average: **1350**.

# Try it yourself

In part 1, change the new point to `[2, 2]`. What is the answer?

<details><summary>Answer</summary>

A. The three A points are the nearest, at distances 1.41, 1 and 1.
</details>
