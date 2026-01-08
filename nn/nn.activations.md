[⬅️ Back to Neural Networks](nn)

# Activations

```py
numpyai.nn.activations
```

Activation functions are non-linear transformations applied to the output of a layer. They allow neural networks to learn more complex patterns by introducing non-linearity into the model - without them, a neural network would behave like a single linear transformation, regardless of how many layers it has.

In Numpy AI, functions can either be used through an `Activation` layer, or through the `activation` argument supported by certain layers such as `Dense` and `Conv2D`.

For example, a network with both a `Dense` and `Activation` layer like this:

```py
import numpyai as npai
from numpyai.nn.layers import Dense, Activation
from numpyai.nn.activations import Sigmoid

network = npai.nn.Network([Dense(32), Activation(Sigmoid())])
```

is equivalent to this:

```py
network = npai.nn.Network([Dense(32, activation=Sigmoid())])
```

Activation functions can also be passed as parameters using their string identifiers:

```py
network = npai.nn.Network([Dense(32, activation='sigmoid')])
```

All activation function instances are callable, taking an array as an input and returning the result of applying the function to each element in it.


## Activation Base Class

```py
numpyai.nn.activations.Activation()
```

Abstract base class from which all neural network activation functions inherit.

### Attributes

> **identifier** : *str* \
The activation function's string identifier.

### `call` method
```py
Activation.call(x)
```

Applies the activation function to each element of `x`.

#### Parameters
> **x** : *NDArray* \
Input array.

#### Returns
> **NDArray** \
Output activations array.

### `derivative` method
```py
Activation.derivative(x)
```

Calculates the derivatives of the activation function with respect to each of element of `x`.

#### Parameters
> **x** : *NDArray* \
Input array.

#### Returns
> **NDArray** \
Array containing the derivatives of the activation function with respect to each element of `x`.


## Linear
```py
numpyai.nn.activations.Linear()
```

Linear (pass-through) activation function, `linear(x) = x`.

### Example
```py
>>> x = np.array([0, 1, 2, 3, 4])
>>> linear = npai.nn.activations.Linear()
>>> linear(x)
array([0, 1, 2, 3, 4])
```


## Sigmoid
```py
numpyai.nn.activations.Sigmoid()
```

Sigmoid activation function, `sigmoid(x) = 1 / (1 + exp(-x))`.

For small values `sigmoid` returns a value close to 0 and for large values it returns a value close to 1.

### Example
```py
>>> x = np.array([-5, -1, 0, 1, 5])
>>> sigmoid = npai.nn.activations.Sigmoid()
>>> sigmoid(x)
array([0.00669285, 0.26894142, 0.5, 0.73105858, 0.99330715])
```


## Tanh
```py
numpyai.nn.activations.Tanh()
```

Hyperbolic tangent activation function, `tanh(x)`.

### Example
```py
>>> x = np.array([-5, -1, 0, 1, 5])
>>> tanh = npai.nn.activations.Tanh()
>>> tanh(x)
array([-0.9999092, -0.76159416,  0.,  0.76159416,  0.9999092])
```


## ReLU
```py
numpyai.nn.activations.ReLU()
```

Rectified linear unit activation function, `relu(x) = max(x, 0)`.

### Example
```py
>>> x = np.array([-5, -1, 0, 1, 5])
>>> relu = npai.nn.activations.ReLU()
>>> relu(x)
array([0, 0, 0, 1, 5])
```


## Leaky ReLU
```py
numpyai.nn.activations.LeakyReLU(alpha=0.3)
```

Leaky rectified linear unit activation function, `leaky_relu(x) = max(x, alpha * x)`.

### Parameters

> **alpha** : *float, optional* \
A float that controls the slope for values lower than 0.
Defaults to 0.3.

### Example
```py
>>> x = np.array([-5, -1, 0, 1, 5])
>>> leaky_relu = npai.nn.activations.LeakyReLU(alpha=0.1)
>>> leaky_relu(x)
array([-0.5, -0.1, 0, 1, 5])
```


## Softmax
```py
numpyai.nn.activations.Softmax()
```

Softmax activation function.

Converts vectors of values to probability distributions.
The elements of the output vector are in the range [0, 1] and sum to 1. 

Each vector in the input is handled independently. The softmax of each vector x is computed as `softmax(x) = exp(x) / reduce_sum(exp(x))`.

### Example
```py
>>> x = np.array([[-1, 0, 1]])
>>> softmax = npai.nn.activations.Softmax()
>>> softmax(x)
array([[0.09003057, 0.24472847, 0.66524096]])
```