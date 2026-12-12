# What is an SVM?

It looks for the border with the **widest gap** between two groups, like the widest street between two rows of houses. A wide gap leaves room for small differences in new data.

# Words to know

| Word | Meaning |
|---|---|
| Margin | The gap between the two groups |
| Support vectors | The examples at the edge of the gap or inside it. Only they decide where the border goes |
| Kernel | The shape of border it can draw |

# Two kernels

| Kernel | Border |
|---|---|
| `linear` | A straight line |
| `rbf` | A curve |

# Two settings

| Setting | Small | Large |
|---|---|---|
| `C` | Allows some mistakes, simpler border | Tries to get every training example right |
| `gamma` (for rbf) | Smooth border | Very wavy border around single points |

When both are large, the model often memorises the examples.

# When to use it

**Good for:** small and medium datasets with a complicated border.
**Not good for:** very large datasets, because training gets slow. Always scale the features first.
