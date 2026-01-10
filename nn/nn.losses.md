[⬅️ Back to Neural Networks](nn)

# Losses

```py
numpyai.nn.losses
```

Loss functions are used to determine the performance of a neural network for a given set of actual outputs and target outputs. They compute the quantity that a network seeks to minimise during training in order to get the best results.

Loss function instances can be passed to the `compile` method of the `Network` class as an argument to set how the network is trained and evaluated:

```py
network.compile(loss=npai.nn.losses.CategoricalCrossentropy())
```

They can also be passed using their string identifiers:

```py
network.compile(loss='categorical_crossentropy')
```

All loss function instances are callable, taking a network's actual outputs and its target outputs as parameters and returning the loss as a float.


## Loss Base Class

```py
numpyai.nn.losses.Loss()
```

Abstract base class from which all neural network loss functions inherit.

### Attributes

> **identifier** : *str* \
The loss function's string identifier.

### `call` method
```py
Loss.call(output, target)
```

Calculates the result of the loss function for a given set of outputs and targets.

#### Parameters
> **output** : *NDArray* \
The network's actual outputs.

> **target** : *NDArray* \
The target outputs of the network.

#### Returns
> **float** \
The resulting loss value.

### `derivative` method
```py
Loss.derivative(output, target)
```

Calculates the derivatives of the loss function with respect to each of the network's outputs.

#### Parameters
> **output** : *NDArray* \
The network's actual outputs.

> **target** : *NDArray* \
The target outputs of the network.

#### Returns
> **NDArray** \
Array containing the derivatives of the loss function with respect to each of the network's outputs.


## MeanAbsoluteError
```py
numpyai.nn.losses.MeanAbsoluteError()
```

Computes the mean of the absolute difference between outputs and targets,
`loss = mean(abs(output - target))`.

### Example
```py
>>> output = np.array([0.5, 0.5, 0.5])
>>> target = np.array([1., 0., 0.])
>>> loss = npai.nn.losses.MeanAbsoluteError()
>>> loss(output, target)
0.5
```


## MeanSquaredError
```py
numpyai.nn.losses.MeanSquaredError()
```

Computes the mean of the squares of errors between outputs and targets,
`loss = mean(square(output - target))`.

### Example
```py
>>> output = np.array([0.5, 0.5, 0.5])
>>> target = np.array([1., 0., 0.])
>>> loss = npai.nn.losses.MeanSquaredError()
>>> loss(output, target)
0.25
```


## BinaryCrossentropy
```py
numpyai.nn.losses.BinaryCrossentropy(from_logits=False)
```

Computes the binary cross-entropy loss between the outputs and targets.

This cross-entropy loss is used for binary classification applications where the target outputs are either 0 or 1.

### Parameters
> **from_logits** : *bool, optional* \
Whether the predicted outputs are represented as 
logits or as probabilities.

### Example
```py
>>> target = np.array([0, 1, 0, 0])
>>> output = np.array([-18.6, 0.51, 2.94, -12.8])
>>> loss = npai.nn.losses.BinaryCrossentropy(from_logits=True)
>>> loss(output, target)
0.8654579497810972
```


## CategoricalCrossentropy
```py
numpyai.nn.losses.CategoricalCrossentropy(from_logits=False)
```

Computes the cross-entropy loss between the outputs and targets.

This cross-entropy loss is used when there are two or more output classes where target outputs are provided in a one-hot representation.

### Parameters
> **from_logits** : *bool, optional* \
Whether the predicted outputs are represented as 
logits or as probabilities.

### Example
```py
>>> target = np.array([[0, 1, 0], [0, 0, 1]])
>>> output = np.array([[0.05, 0.95, 0], [0.1, 0.8, 0.1]])
>>> loss = npai.nn.losses.CategoricalCrossentropy()
>>> loss(output, target)
1.176939193690798
```
