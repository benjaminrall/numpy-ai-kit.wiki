# Layers

Layers are the basic building blocks of all neural networks. All layers take in an input tensor and perform some computation on it to produce an output tensor. They also maintain a state, and some have trainable variables that are used during their computation.

A layer instance is callable, taking a numpy array as an input and returning the output of the layer:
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
- **activation**: Instance of an activation function object, such as `pyai.nn.activations.relu`, or the string name of an activation function such as `'relu'`.

### Input
Numpy array with any shape.

### Output
Numpy array with the same shape as the input.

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
- **units**: Positive integer. The amount of units in the output.
- **activation**: Activation function to use. If `None` is specified, no activation is applied.
- **weight_initialiser**: Initialiser for the `weights` matrix.
- **bias_initialiser**: Initialiser for the `bias` vector.
- **weight_regulariser**: Regulariser function applied to the `weights` matrix.

### Input
Numpy array with shape `(batch_size, ..., input_dim)`.

### Output
Numpy array with shape `(batch_size, ..., units)`.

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

A layer that performs spatial convolution over 2D data. It implements the operation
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
- **filters**: Positive integer. The amount of output filters in the convolution and therefore the dimensionality of the output space.
- **kernel_size**: Tuple of 2 integers specifying the height and width of the 2D kernels.
- **strides**: Tuple of 2 integers specifying the strides of the convolution along the height and width.
- **activation**: Activation function to use. If `None` is specified, no activation is applied.
- **kernel_initialiser**: Initialiser for the `kernels` matrix.
- **bias_initialiser**: Initialiser for the `bias` vector.
- **kernel_regulariser**: Regulariser function applied to the `kernels` matrix.

### Input
A 4D Numpy array with shape `(batch_size, rows, cols, channels)`. If a tensor with shape `(batch_size, rows, cols)` is provided, a `channels` size of 1 is implied.

### Output
A 4D Numpy array with shape `(batch_size, new_rows, new_cols, filters)`. The `rows` and `cols` values are changed depending on the `kernel_size` and `strides`.

## MaxPooling2D
```py
pyai.nn.layers.MaxPooling2D(
    pool_size=(2, 2), 
    strides=None
)
```

A layer that performs the max pooling operation for 2D spatial data. It downsamples the input along its height and width by taking the maximum value over an input window (of size defined by `pool_size`) for each channel of the input. The window is shifted by `strides` along each dimension.

### Example
```py
>>> inputs = np.array([[[1.0, 2.0, 3.0],
...                     [4.0, 5.0, 6.0],
...                     [7.0, 8.0, 9.0]]])
>>> layer = pyai.nn.layers.MaxPooling2D(pool_size=(2, 2), strides=(1, 1))
>>> outputs = layer(inputs)
>>> outputs.shape
(1, 2, 2)
>>> outputs
array([[[5., 6.],
        [8., 9.]]])
```

### Arguments
- **pool_size**: Tuple of 2 integers specifying the height and width of the pooling window.
- **strides**: Tuple of 2 integers specifying the strides of the pooling window along the height and width. If `strides` is `None`, it will default to `pool_size`.

### Input
A 4D Numpy array with shape `(batch_size, rows, cols, channels)` or a 3D Numpy array with shape `(batch_size, rows, cols)`, where the input is treated as if it has a `channels` size of 1.

### Output
A 4D Numpy array with shape `(batch_size, output_rows, output_cols, channels)` or a 3D Numpy array with shape `(batch_size, output_rows, output_cols)`, depending on the dimensionality of the input. The number of output rows and columns can be calculated using: `output_shape = (input_shape - pool_size) // strides + 1`.

## AveragePooling2D
```py
pyai.nn.layers.AveragePooling2D(
    pool_size=(2, 2), 
    strides=None
)
```

A layer that performs the average pooling operation for 2D spatial data. It downsamples the input along its height and width by taking the average value over an input window (of size defined by `pool_size`) for each channel of the input. The window is shifted by `strides` along each dimension.

### Example
```py
>>> inputs = np.array([[[1.0, 2.0, 3.0],
...                     [4.0, 5.0, 6.0],
...                     [7.0, 8.0, 9.0]]])
>>> layer = pyai.nn.layers.AveragePooling2D(pool_size=(2, 2), strides=(1, 1))
>>> outputs = layer(inputs)
>>> outputs.shape
(1, 2, 2)
>>> outputs
array([[[3., 4.],
        [6., 7.]]])
```

### Arguments
- **pool_size**: Tuple of 2 integers specifying the height and width of the pooling window.
- **strides**: Tuple of 2 integers specifying the strides of the pooling window along the height and width. If `strides` is `None`, it will default to `pool_size`.

### Input
A 4D Numpy array with shape `(batch_size, rows, cols, channels)` or a 3D Numpy array with shape `(batch_size, rows, cols)`, where the input is treated as if it has a `channels` size of 1.

### Output
A 4D Numpy array with shape `(batch_size, output_rows, output_cols, channels)` or a 3D Numpy array with shape `(batch_size, output_rows, output_cols)`, depending on the dimensionality of the input. The number of output rows and columns can be calculated using: `output_shape = (input_shape - pool_size) // strides + 1`.

## Flatten
```py
pyai.nn.layers.Flatten()
```

Flattens the input without affecting the batch size.

### Example
```py
>>> input_shape = (10, 28, 28, 3)
>>> inputs = np.random.normal(size=input_shape)
>>> layer = pyai.nn.layers.Flatten()
>>> outputs = layer(inputs)
>>> outputs.shape
(10, 2352)
```

### Input
Numpy array with shape `(batch_size, ...)`.

### Output
A 2D Numpy array with shape `(batch_size, flattened_dims)`.

## Dropout
```py
pyai.nn.layers.Dropout(rate)
```

A layer that applies dropout regularisation to the input. It randomly sets input units to 0 with a frequency of `rate` at each step during training, which helps prevent overfitting. Inputs not set to 0 are scaled up by `1 / (1 - rate)` such that the sum over all inputs is unchanged.

Dropout only applies when the layer is called with `training=True`. This means that no values are dropped during inference.

### Example
```py
>>> np.random.seed(7)
>>> inputs = np.arange(10).reshape((5, 2))
>>> inputs
array([[0, 1],
       [2, 3],
       [4, 5],
       [6, 7],
       [8, 9]])
>>> layer = pyai.nn.layers.Dropout(0.2)
>>> outputs = layer(inputs, training=True)
>>> outputs
array([[ 0. ,  1.25],
       [ 2.5,  3.75],
       [ 0. ,  6.25],
       [ 7.5,  8.75],
       [10. , 11.25]])
```

### Arguments
- **rate**: Float between 0 and 1, the fraction of the input units to drop.

### Input
Numpy array with any shape.

### Output
Numpy array with the same shape as the input.