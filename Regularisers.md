Regularisers allow you to apply penalties on layer variables during optimisation. These penalties are summed into the loss function that the network optimises.

The names of arguments used for passing regularisers to layers depends on the layer. 
For example, the `Dense` layer uses `weight_regulariser`:

```py
from pyai.nn.layers import Dense
from pyai.nn import regularisers

layer = Dense(
    units=32,
    weight_regulariser=regularisers.L1L2(1e-5, 1e-4)
)
```

All built-in regularisers can also be passed using their string identifiers:

```py
layer = Dense(
    units=32,
    weight_regulariser='l1l2'
)
```

All regularisers can be called like a function, with a single Numpy array passed as a parameter. The output will be a float representing the regularisation penalty for that given set of inputs.

## L1
```py
pyai.nn.regularisers.L1(factor=0.01)
```

A regulariser that applies an L1 regularisation penalty.

The L1 regularisation penalty is computed as: `loss = factor * reduce_sum(abs(x))`.

### Example
```py
>>> x = np.array([-1, 0.5, 4, -0.2]
>>> regulariser = pyai.nn.regularisers.L1()
>>> regulariser(x)
0.057
```

### Arguments
- **factor**: A float value. The L1 regularisation factor.

## L2
```py
pyai.nn.regularisers.L2(factor=0.01)
```

A regulariser that applies an L2 regularisation penalty.

The L2 regularisation penalty is computed as: `loss = factor * reduce_sum(square(x))`.

### Example
```py
>>> x = np.array([-1, 0.5, 4, -0.2]
>>> regulariser = pyai.nn.regularisers.L2()
>>> regulariser(x)
0.1729
```

### Arguments
- **factor**: A float value. The L2 regularisation factor.

## L1L2
```py
pyai.nn.regularisers.L1L2(l1_factor=0.01, l2_factor=0.01)
```

A regulariser that applies both L1 and L2 regularisation penalties.

The L1 regularisation penalty is computed as: `loss = l1_factor * reduce_sum(abs(x))`.

The L2 regularisation penalty is computed as: `loss = l2_factor * reduce_sum(square(x))`.

### Example
```py
>>> x = np.array([-1, 0.5, 4, -0.2]
>>> regulariser = pyai.nn.regularisers.L1L2()
>>> regulariser(x)
0.2299
```

### Arguments
- **l1_factor**: A float value. The L1 regularisation factor.
- **l2_factor**: A float value. The L2 regularisation factor.