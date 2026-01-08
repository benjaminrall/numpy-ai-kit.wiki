[⬅️ Back to Neural Networks](nn)

# Regularisers

```py
numpyai.nn.regularisers
```

Regularisation helps to improve model generalisation by adding a penalty term to the loss function based on the magnitude of layer weights. 

Regulariser instances can be passed to layers as arguments. The names of regulariser parameters are layer-specific. 
For example, the `Dense` layer uses `weight_regulariser`:

```py
from numpyai.nn.layers import Dense
from numpyai.nn.regularisers import L1L2

layer = Dense(units=32, weight_regulariser=L1L2(1e-5, 1e-4))
```

Regularisers can also be passed as parameters using their string identifiers:

```py
layer = Dense(units=32, weight_regulariser='l1l2')
```

All regulariser instances are callable, taking an array of weights as an input and returning the regularisation penalty for that array as a float.

## Regulariser Base Class

```py
numpyai.nn.regularisers.Regulariser()
```

Abstract base class from which all neural network regularisers inherit.

### Attributes

> **identifier** : *str* \
The regulariser's string identifier.

### `call` method
```py
Regulariser.call(x)
```

Calculates the total regularisation penalty for the input.

#### Parameters
> **x** : *NDArray* \
Input array.

#### Returns
> **float** \
The resulting regularisation penalty.

### `derivative` method
```py
Regulariser.derivative(x)
```

Calculates the derivative of the regularisation penalty with respect to each element in `x`.

#### Parameters
> **x** : *NDArray* \
Input array.

#### Returns
> **NDArray** \
Array containing the derivatives of the regularisation penalty with respect to each element of `x`.


## L1
```py
numpyai.nn.regularisers.L1(factor=0.01)
```

A regulariser that applies an L1 regularisation penalty, `loss = factor * reduce_sum(abs(x))`.

### Parameters
> **factor**: *float, optional* \
The L1 regularisation factor.

### Example
```py
>>> x = np.array([-1.0, 0.5, 4.0, -0.2])
>>> regulariser = npai.nn.regularisers.L1()
>>> regulariser(x)
0.057
```


## L2
```py
numpyai.nn.regularisers.L2(factor=0.01)
```

A regulariser that applies an L2 regularisation penalty, `loss = factor * reduce_sum(square(x))`.

### Parameters
> **factor**: *float, optional* \
The L2 regularisation factor.

### Example
```py
>>> x = np.array([-1.0, 0.5, 4.0, -0.2])
>>> regulariser = npai.nn.regularisers.L2()
>>> regulariser(x)
0.1729
```


## L1L2
```py
numpyai.nn.regularisers.L1L2(l1_factor=0.01, l2_factor=0.01)
```

A regulariser that applies both L1 and L2 regularisation penalties, 
`loss = l1(x) + l2(x)`.

### Parameters
> **l1_factor**: *float, optional* \
The L1 regularisation factor.

> **l2_factor**: *float, optional* \
The L2 regularisation factor.

### Example
```py
>>> x = np.array([-1.0, 0.5, 4.0, -0.2])
>>> regulariser = npai.nn.regularisers.L1L2()
>>> regulariser(x)
0.2299
```
