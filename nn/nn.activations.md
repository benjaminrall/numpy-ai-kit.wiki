# Activations

Activation functions can either be used through an `Activation` layer, or through the `activation` argument supported by certain forward layers such as `Dense` and `Conv2D`.

For example, a network with both a `Dense` and `Activation` layer like this:

```py
from pyai.nn.layers import Dense, Activation
from pyai.nn.activations import Sigmoid

network = pyai.nn.Network([Dense(32), Activation(Sigmoid())])
```

is equivalent to this:

```py
network = pyai.nn.Network([Dense(32, activation=Sigmoid())])
```

All built-in activation functions can also be passed using their string identifiers:

```py
network = pyai.nn.Network([Dense(32, activation='sigmoid')])
```

An activation function instance is callable, taking a numpy array as an input and returning the result of applying its function to it.

## Linear
```py
pyai.nn.activations.Linear()
```

Applies a linear activation function, `a(x) = x`.

### Example
```py
>>> x = np.arange(5)
>>> a = pyai.nn.activations.Linear()
>>> a(x)
array([0, 1, 2, 3, 4])
```

## Sigmoid
```py
pyai.nn.activations.Sigmoid()
```

Applies the sigmoid activation function, `sigmoid(x) = 1 / (1 + exp(-x))`.

For small values `sigmoid` returns a value close to 0 and for large values it returns a value close to 1.

### Example
```py
>>> x = np.array([-5, -1, 0, 1, 5])
>>> sigmoid = pyai.nn.activations.Sigmoid()
>>> sigmoid(x)
array([0.00669285, 0.26894142, 0.5, 0.73105858, 0.99330715])
```

## Tanh
```py
pyai.nn.activations.Tanh()
```

Applies the hyperbolic tangent activation function.

### Example
```py
>>> x = np.array([-5, -1, 0, 1, 5])
>>> tanh = pyai.nn.activations.Tanh()
>>> tanh(x)
array([-0.9999092, -0.76159416,  0.,  0.76159416,  0.9999092])
```

## ReLU
```py
pyai.nn.activations.ReLU()
```

Applies the rectified linear unit activation function, `relu(x) = max(x, 0)`.

### Example
```py
>>> x = np.array([-5, -1, 0, 1, 5])
>>> relu = pyai.nn.activations.ReLU()
>>> relu(x)
array([0, 0, 0, 1, 5])
```

## Softmax
```py
pyai.nn.activations.Softmax()
```

Applies the softmax activation function.

Softmax converts a vector of values to a probability distribution. The elements of the output vector are in range (0, 1) and sum to 1. 

Each vector in the input is handled independently. The softmax of each vector x is computed as `softmax(x) = exp(x) / reduce_sum(exp(x))`

### Example
```py
>>> x = np.array([[-1, 0, 1]])
>>> softmax = pyai.nn.activations.Softmax()
>>> softmax(x)
array([[0.09003057, 0.24472847, 0.66524096]])
```