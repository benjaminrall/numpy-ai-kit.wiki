[⬅️ Back to Neural Networks](nn)

# Metrics

```py
numpyai.nn.metrics
```

Metrics are used to evaluate the performance of a neural network for a given set of actual outputs and target outputs. Unlike loss functions, they aren't utilised by the network during training, and are solely for human evaluation and comparison.

Metric instances can be passed to the `compile` method of the `Network` class as an argument:

```py
network.compile(metrics=[npai.nn.metrics.CategoricalAccuracy()])
```

They can also be passed using their string identifiers:

```py
network.compile(metrics=['categorical_accuracy'])
```

Or, for greater flexibility, as arbitrary functions mapping `(output, target) -> float`:

```py
def mse(output: NDArray, target: NDArray) -> float:
    return float(np.mean(np.square(output - target)))

network.compile(metrics=[mse])
```

Metrics are displayed when fitting or evaluating a network verbosely, and are also returned by the `evaluate` as a dictionary mapping metric names to their results.

All metric instances are callable, taking a network's actual outputs and its target outputs as parameters and returning the metric output as a float.


## Metric Base Class

```py
numpyai.nn.metrics.Metric(display_name=None)
```

Abstract base class from which all neural network metrics inherit.

### Parameters
> **display_name** : *Optional[str], optional* \
Optional override for the metric's display name, as it appears during
fitting/evaluation or when returned from the `evaluate` method.
When set to None, defaults to the metric's string identifier.

### Attributes

> **identifier** : *str* \
The metric's string identifier.

### `call` method
```py
Metric.call(output, target)
```

Calculates the result of the metric for a given set of outputs and targets.

#### Parameters
> **output** : *NDArray* \
The network's actual outputs.

> **target** : *NDArray* \
The target outputs of the network.

#### Returns
> **float** \
The resulting metric value.

## Accuracy
```py
numpyai.nn.metrics.Accuracy(display_name='accuracy')
```

Calculates how often outputs exactly equal the targets.

### Example
```py
>>> output = np.array([0, 2, 3, 4])
>>> target = np.array([1, 2, 3, 4])
>>> metric = npai.nn.metrics.Accuracy()
>>> metric(output, target)
0.75
```


## BinaryAccuracy
```py
numpyai.nn.metrics.BinaryAccuracy(
    display_name='binary_accuracy', 
    threshold=0.5
)
```

Calculates how often outputs match binary labels.

### Parameters
> **threshold** : *float, optional*
Threshold to decide whether prediction values are treated as 1 or 0.
Defaults to 0.5.

### Example
```py
>>> output = np.array([0.98, 1, 0, 0.6])
>>> target = np.array([1, 1, 0, 0])
>>> metric = npai.nn.metrics.BinaryAccuracy()
>>> metric(output, target)
0.75
```

## CategoricalAccuracy
```py
numpyai.nn.metrics.CategoricalAccuracy(display_name='categorical_accuracy')
```

Calculates how often outputs match one-hot labels.    

Works with both logits and probabilities as predicted outputs.
    
### Example
```py
>>> output = np.array([[0.1, 0.9, 0.8], [0.05, 0.95, 0]])
>>> target = np.array([[0, 0, 1], [0, 1, 0]])
>>> metric = npai.nn.metrics.CategoricalAccuracy()
>>> metric(output, target)
0.5
```

## BinaryCrossentropy
```py
numpyai.nn.metrics.BinaryCrossentropy(
    display_name='binary_crossentropy',
    from_logits=False
)
```

Computes the binary cross-entropy between the outputs and targets.

### Parameters
> **from_logits** : *bool, optional*
Whether the predicted outputs are represented as 
logits or as probabilities.


### Example
```py
>>> output = np.array([[0.6, 0.4], [0.4, 0.6]])
>>> target = np.array([[0, 1], [0, 0]])
>>> metric = npai.nn.metrics.BinaryCrossentropy()
>>> metric(output, target)
0.814924454847114
```

## CategoricalCrossentropy
```py
numpyai.nn.metrics.CategoricalCrossentropy(
    display_name='categorical_crossentropy',
    from_logits=False
)
```

Computes the categorical cross-entropy between the outputs and targets.

### Parameters
> **from_logits** : *bool, optional*
Whether the predicted outputs are represented as 
logits or as probabilities.

### Example
```py
>>> output = np.array([[0.05, 0.95, 0], [0.1, 0.8, 0.1]])
>>> target = np.array([[0, 1, 0], [0, 0, 1]])
>>> metric = npai.nn.metrics.CategoricalCrossentropy()
>>> metric(output, target)
1.1769391936917981
```


## MeanSquaredError
```py
numpyai.nn.metrics.MeanSquaredError(display_name='mean_squared_error')
```

Computes the mean of the squared error between outputs and targets.

### Example
```py
>>> output = np.array([[0, 1], [0, 0]])
>>> target = np.array([[1, 1], [0, 0]])
>>> metric = npai.nn.metrics.MeanSquaredError()
>>> metric(output, target)
0.25
```

## RootMeanSquaredError
```py
numpyai.nn.metrics.RootMeanSquaredError(display_name='root_mean_squared_error')
```

Computes the root of the mean of the squared error between outputs and targets.

### Example
```py
>>> output = np.array([[0, 1], [0, 0]])
>>> target = np.array([[1, 1], [0, 0]])
>>> metric = npai.nn.metrics.RootMeanSquaredError()
>>> metric(output, target)
0.5
```

## MeanAbsoluteError
```py
numpyai.nn.metrics.MeanAbsoluteError(display_name='mean_absolute_error')
```

Computes the mean of the absolute error between outputs and targets.

### Example
```py
>>> output = np.array([[0, 1], [0, 0]])
>>> target = np.array([[1, 1], [0, 0]])
>>> metric = npai.nn.metrics.MeanAbsoluteError()
>>> metric(output, target)
0.25
```