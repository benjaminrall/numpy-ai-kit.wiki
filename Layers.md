Layers are the basic building blocks of all neural networks. All layers take in an input tensor and perform some computation on it to produce an output tensor. They also maintain a state, and some have trainable variables that are used during their computation.

A layer instance is callable, taking a numpy array as an input:
```py
import numpy as np
from pyai.nn.layers import Dense

layer = Dense(10)
inputs = np.arange(100).reshape((5, 20))
outputs = layer(inputs)
```

Their variables can be accessed as a list:
```py
>>> layer.variables
[<array(shape=(20, 10), dtype=float64)>, <array(shape=(10,), dtype=float64)>]
```

## Activation
```py
pyai.nn.layers.Activation(activation)
```

Applies an activation function to a tensor.
### Example
```py
>>> layer = pyai.nn.layers.Activation('relu')
>>> inputs = np.array([[-3.0, 1.0, 2.0], [0.0, 4.0, -1.0]])
>>> layer(inputs)
array([[0., 1., 2.],
       [0., 4., 0.]])
```

### Arguments
- **activation**: An instance of an activation function object, such as `pyai.nn.activations.relu`, or the string name of an activation function such as `'relu'`

### Input
An N-D tensor with any arbitrary shape.

### Output shape
An N-D tensor with the same shape as the input.

## Dense
```py
pyai.nn.layers.Dense(
    units,
    activation=None,
    weight_initialiser='glorot_uniform',
    bias_initialiser='zeros',
    weight_regulariser=None
)
```

A regular densely-connected neural network layer.

`Dense` implements the operation `output = activation(dot(input, weights) + bias)` where `activation` is the element-wise activation function passed as the `activation` argument, `weights` is a weights matrix created by the layer, and `bias` is a bias vector created by the layer.

If the input to the layer has a rank greater than 2, then `Dense` computes the dot product between the `inputs` and `weights` along the last axis of the `inputs` and axis 0 of the `weights`.

### Example
```py
>>> layer = pyai.nn.layers.Dense(4, 'relu', 'ones')
>>> inputs = np.arange(20).reshape((2, 10))
>>> outputs = layer(inputs)
>>> # The layer takes an input of size (2, 10) and produces an 
>>> # output of shape (2, 4), since the Dense layer has 4 units.
>>> outputs.shape
(2, 4)
```

### Arguments
- **units**: Positive integer, the amount of units in the output.
- **activation**: Activation function to use. If 'None' is specified, no activation is applied.
- **weight_initialiser**: Initialiser for the `weights` matrix.
- **bias_initialiser**: Initialiser for the `bias` vector.
- **weight_regulariser**: Regulariser function applied to the `weights` matrix.

### Input
An N-D tensor with shape: `(batch_size, ..., input_dim)`.

### Output
An N-D tensor with shape: `(batch_size, ..., units)`.

## Conv2D
```py
pyai.nn.layers.Conv2D(
    filters,
    kernel_size,
    strides=(1, 1),
    activation=None,
    kernel_initialiser='glorot_uniform',
    bias_initialiser='zeros',
    kernel_regulariser=None
)
```

A 2D convolution layer that performs spatial convolution over images. It implements the operation
`output = activation(conv2d(inputs, kernel) + bias)`.

This layer creates convolutional kernels that are convolved with the layer input to produce a tensor of outputs. It also creates a bias vector that is added to the outputs, and if `activation` is not `None`, then an activation function is also applied.

### Example
```py
>>> # The inputs are 10 28x28 images with 3 channels for RGB.
>>> input_shape = (10, 28, 28, 3)
>>> inputs = np.random.normal(size=input_shape)
>>> layer = pyai.nn.layers.Conv2D(16, (3, 3), activation='relu')
>>> outputs = layer(inputs)
>>> outputs.shape
(10, 26, 26, 16)
```

### Arguments
- **filters**: Positive integer, the amount of output filters in the convolution and therefore the dimensionality of the output space.
- **kernel_size**: A tuple of 2 integers specifying the height and width of the 2D kernels
- **strides**: A tuple of 2 integers specifying the strides of the convolution along the height and width.
- **activation**: Activation function to use. If 'None' is specified, no activation is applied.
- **kernel_initialiser**: Initialiser for the `kernels` matrix.
- **bias_initialiser**: Initialiser for the `bias` vector.
- **kernel_regulariser**: Regulariser functino applied to the `kernels` matrix.

### Input
A 4D tensor with shape: `(batch_size, rows, cols, channels)`. If a tensor with shape `(batch_size, rows, cols)` is provided, a `channels` size of 1 is implied.

### Output
A 4D tensor with shape: `(batch_size, new_rows, new_cols, filters)`. The `rows` and `cols` values are changed depending on the `kernel_size` and `strides`.

## MaxPooling2D

### Example

### Arguments

### Input

### Output

## AveragePooling2D

### Example

### Arguments

### Input

### Output

## Flatten

### Example

### Arguments

### Input

### Output

## Dropout

### Example

### Arguments

### Input

### Output