# Losses

Loss functions are used to determine the performance of a neural network for a given set of actual outputs and target outputs. They compute the quantity that a network should seek to minimise during training in order to get the best results.

Loss functions are passed as a paramater to the `compile` method of the `Network` class to determine how the network is trained and evaluated.

```py
network.compile(loss=pyai.nn.losses.CategoricalCrossentropy())
```

All built-in loss functions can also be passed using their string identifiers:

```py
network.compile(loss='categorical_crossentropy')
```

A loss function instance is callable, taking a network's actual output and its target output as parameters and returning the loss as a float.

## MeanSquaredError
```py
pyai.nn.losses.MeanSquaredError()
```

Computes the mean of the squares of errors between outputs and targets. 

`loss = mean(square(output - target))`

### Example
```py
>>> output = np.array([0.5, 0.5, 0.5])
>>> target = np.array([1., 0., 0.])
>>> loss = MeanSquaredError()
>>> loss(output, target)
0.25
```

## BinaryCrossentropy
```py
pyai.nn.losses.BinaryCrossentropy(from_logits=False)
```

Computes the cross-entropy loss between the outputs and targets.

This cross-entropy loss is used for binary classification applications where the target outputs are either 0 or 1.

### Example
```py
>>> target = np.array([0, 1, 0, 0])
>>> output = np.array([-18.6, 0.51, 2.94, -12.8])
>>> loss = pyai.nn.losses.BinaryCrossentropy(from_logits=True)
>>> loss(output, target)
0.8654579497810972
```

### Arguments
- **from_logits**: Boolean. Whether the predicted outputs are represented as logits or as probabilities.

## CategoricalCrossentropy
```py
pyai.nn.losses.CategoricalCrossentropy(from_logits=False)
```

Computes the cross-entropy loss between the outputs and targets.

This cross-entropy loss is used when there are two or more output classes where target outputs are provided in a `one_hot` representation.

### Example
```py
>>> target = np.array([[0, 1, 0], [0, 0, 1]])
>>> output = np.array([[0.05, 0.95, 0], [0.1, 0.8, 0.1]])
>>> loss = pyai.nn.losses.CategoricalCrossentropy()
>>> loss(output, target)
1.176939193690798
```

### Arguments
- **from_logits**: Boolean. Whether the predicted outputs are represented as logits or as probabilities.
