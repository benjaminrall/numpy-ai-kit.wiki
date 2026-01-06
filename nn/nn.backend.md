# Neural Network Backend

Neural networks backend API that consists of activation, loss, and regularisation functions used by the `pyai.nn` classes.

## Activations

### `sigmoid` method
```py
pyai.nn.backend.sigmoid(x)
```

Applies the sigmoid activation function to the input array.

### `stable_sigmoid` method
```py
pyai.nn.backend.stable_sigmoid(x)
```

Applies a numerically stable sigmoid activation function to the input array.

This method avoids overflow by calculating exponentials for negative and positive values separately.

### `tanh` method
```py
pyai.nn.backend.tanh(x)
```

Applies the hyperbolic tangent activation function to the input array.

### `relu` method
```py
pyai.nn.backend.relu(x)
```

Applies the rectified linear unit activation function to the input array.

### `softmax` method
```py
pyai.nn.backend.softmax(x)
```

Applies the softmax activation function to the input array.

## Losses

### `normalise_output` method
```py
pyai.nn.backend.normalise_output(output, from_logits)
```

Normalises a given output array to be used in a loss function.

### `mean_squared_error` method
```py
pyai.nn.backend.mean_squared_error(output, target)
```

Calculates the mean squared error loss between an output and target.

### `binary_crossentropy` method
```py
pyai.nn.backend.binary_crossentropy(output, target, from_logits=False)
```

Calculates the binary cross-entropy loss between an output and target.

### `categorical_crossentropy` method
```py
pyai.nn.backend.categorical_crossentropy(output, target, from_logits=False)
```

Calculates the categorical cross-entropy loss between an output and target.

## Regularisers

### `l1` method
```py
pyai.nn.backend.l1(factor, x)
```

Calculates the L1 regularisation penalty of a given input.

### `l2` method
```py
pyai.nn.backend.l2(factor, x)
```

Calculates the L2 regularisation penalty of a given input.
