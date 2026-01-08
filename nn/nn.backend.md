[⬅️ Back to Neural Networks](nn)

# Neural Networks Backend

```py
numpyai.nn.backend
```

Neural networks backend API that consists of base activation, loss, and regularisation functions used in their respective `numpyai.nn` classes.


## Activations

### `sigmoid` method
```py
numpyai.nn.backend.sigmoid(x)
```

Sigmoid activation function, `sigmoid(x) = 1 / (1 + exp(-x))`.

For small values `sigmoid` returns a value close to 0 and for large values it returns a value close to 1.

#### Parameters
> **x** : *NDArray* \
Input array.

#### Returns
> **NDArray** \
Output array.


### `stable_sigmoid` method
```py
numpyai.nn.backend.stable_sigmoid(x)
```

Numerically stable sigmoid activation function.

This method avoids overflow by calculating exponentials 
for negative and positive values separately.

#### Parameters
> **x** : *NDArray* \
Input array.

#### Returns
> **NDArray** \
Output array.

### `relu` method
```py
numpyai.nn.backend.relu(x)
```

Rectified linear unit activation function, `relu(x) = max(x, 0)`.

#### Parameters
> **x** : *NDArray* \
Input array.

#### Returns
> **NDArray** \
Output array.

### `leaky_relu` method
```py
numpyai.nn.backend.leaky_relu(x, alpha=0.3)
```

Leaky rectified linear unit activation function, `leaky_relu(x) = max(x, alpha * x)`.

#### Parameters
> **x** : *NDArray* \
Input array.

> **alpha** : *float, optional* \
A float that controls the slope for values lower than 0.
Defaults to 0.3.

#### Returns
> **NDArray** \
Output array.

### `softmax` method
```py
numpyai.nn.backend.softmax(x)
```

Softmax activation function.

Converts vectors of values to probability distributions.
The elements of the output vector are in the range [0, 1] and sum to 1. 

Each vector in the input is handled independently. The softmax of each vector x is computed as `softmax(x) = exp(x) / reduce_sum(exp(x))`.

#### Parameters
> **x** : *NDArray* \
Input array.

#### Returns
> **NDArray** \
Output array.


## Losses

### `normalise_output` method
```py
numpyai.nn.backend.normalise_output(output, from_logits)
```

Normalises a given output array to be used in loss functions.

Equivalent to softmax when `from_logits` is set to True.

#### Parameters
> **output** : *NDArray* \
Output array to be normalised.

> **from_logits** : *bool* \
Whether the predicted outputs are represented as 
logits or as probabilities.

#### Returns
> **NDArray** \
Resulting normalised array.

### `mean_absolute_error` method
```py
numpyai.nn.backend.mean_absolute_error(output, target)
```

Computes the mean of the absolute difference between outputs and targets,
`loss = mean(abs(output - target))`.

#### Parameters
> **output** : *NDArray* \
The network's actual outputs.

> **target** : *NDArray* \
The target outputs of the network.

#### Returns
> **float** \
The resulting mean absolute error.

### `mean_squared_error` method
```py
numpyai.nn.backend.mean_squared_error(output, target)
```

Computes the mean of the squares of errors between outputs and targets,
`loss = mean(square(output - target))`.

#### Parameters
> **output** : *NDArray* \
The network's actual outputs.

> **target** : *NDArray* \
The target outputs of the network.

#### Returns
> **float** \
The resulting mean squared error.

### `binary_crossentropy` method
```py
numpyai.nn.backend.binary_crossentropy(output, target, from_logits=False)
```

Computes the binary cross-entropy loss between the outputs and targets.

This cross-entropy loss is used for binary classification applications where the target outputs are either 0 or 1.

#### Parameters
> **output** : *NDArray* \
The network's actual outputs.

> **target** : *NDArray* \
The target outputs of the network.

> **from_logits** : *bool, optional* \
Whether the predicted outputs are represented as 
logits or as probabilities.

#### Returns
> **float** \
The resulting binary cross-entropy.

### `categorical_crossentropy` method
```py
numpyai.nn.backend.categorical_crossentropy(output, target, from_logits=False)
```

Computes the categorical cross-entropy loss between the outputs and targets.

This cross-entropy loss is used when there are two or more output classes where target outputs are provided in a one-hot representation.

#### Parameters
> **output** : *NDArray* \
The network's actual outputs.

> **target** : *NDArray* \
The target outputs of the network.

> **from_logits** : *bool, optional* \
Whether the predicted outputs are represented as 
logits or as probabilities.

#### Returns
> **float** \
The resulting categorical cross-entropy.

## Regularisers

### `l1` method
```py
numpyai.nn.backend.l1(factor, x)
```

Calculates the L1 regularisation penalty, `loss = factor * reduce_sum(abs(x))`.

#### Parameters
> **factor** : *float* \
The L1 regularisation factor.

> **x** : *NDArray* \
Input array.

#### Returns
> **float** \
The resulting L1 regularisation penalty.

### `l2` method
```py
numpyai.nn.backend.l2(factor, x)
```

Calculates the L2 regularisation penalty, `loss = factor * reduce_sum(square(x))`.

#### Parameters
> **factor** : *float* \
The L2 regularisation factor.

> **x** : *NDArray* \
Input array.

#### Returns
> **float** \
The resulting L2 regularisation penalty.
