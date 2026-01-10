[⬅️ Back to Neural Networks](nn)

# Layers

```py
numpyai.nn.layers
```

Layers are the basic building blocks of all neural networks. All layers take in an input array and perform some computation on it to produce an output. They may also maintain a state and use trainable variables in their computation, which are updated when training the network.

Layer instances are callable, taking an array as an input and returning the output of the layer.

## Layer Base Class

```py
numpyai.nn.layers.Layer()
```

Abstract base class from which all neural network layers inherit.

### Attributes

> **trainable** : *bool* \
Whether the layer is trainable.

> **built** : *bool* \
Whether the layer has been built.

> **input_shape** : *tuple[int, ...]* \
The shape of the input the layer expects. Only valid after the layer has been built.

> **output_shape** : *tuple[int, ...]* \
The shape of the output produced by the layer. Only valid after the layer has been built.

### `build` method
```py
Layer.build(input_shape)
```

Builds the layer for a given input shape.

#### Parameters
> **input_shape** : *tuple[int, ...]* \
The shape of the input to the layer.
Should not include the batch dimension.

#### Returns
> **tuple[int, ...]** \
The output shape of the layer.


### `call` method
```py
Layer.call(inputs, **kwargs)
```

Calculates the output of the layer for a given input.

#### Parameters
> **inputs** : *NDArray* \
Input data with shape `(n_batches, *input_shape)`.

> **\*\*kwargs** : *dict, optional* \
Additional keyword arguments used to determine layer behaviour. For example, the `training` argument (boolean) is used to allow different behaviour during training and inference in dropout layers.

#### Returns
> **NDArray** \
Outputs of the layer with shape `(n_batches, *output_shape)`.


### `backward` method
```py
Layer.backward(derivatives, optimiser)
```

Performs a backwards pass through the layer, calculating gradients 
and applying updates to trainable variables via the optimiser.

#### Parameters
> **derivatives** : *NDArray* \
The gradients of the loss with respect to the layer's output, typically received from the subsequent layer.

> **optimiser** : *Optimiser* \
The optimiser instance used to update the layer's trainable variables based on calculated gradients.

#### Returns
> **NDArray** \
The gradients of the loss with respect to the layer's input, to be passed to the previous layer.


## Trainable Layer Base Class

```py
numpyai.nn.layers.TrainableLayer()
```

Abstract base class from which all layers with trainable variables inherit.

Inherits from the Layer base class.

### Attributes

> **n_variables** : *int* \
Number of variables that the layer contains.

> **parameters** : *int* \
Number of parameters that the layer contains.

### `penalty` method

```py
TrainableLayer.penalty()
```

Calculates the regularisation penalty of the layer's variables.

#### Returns
> **float** \
The layer's total regularisation penalty.

### `get_variables` method

```py
TrainableLayer.get_variables()
```

Retrieves the layer's variables as a list of arrays.

#### Returns
> **list[NDArray]** \
A list containing each of the layer's variables.

#### Raises
> **RuntimeError** \
If the layer has not yet been built.

### `set_variables` method

```py
TrainableLayer.set_variables(variables)
```

Sets the layer's variables from a list of arrays.

#### Parameters
> **variables** : *list[NDArray]* \
A list containing each of the layer's new variables.

#### Raises
> **RuntimeError** \
If the layer has not yet been built.

> **ValueError** \
If the provided variables do not match the layer's specification.


## Dense
```py
numpyai.nn.layers.Dense(
    units,
    activation='linear',
    weight_initialiser='glorot_uniform',
    bias_initialiser='zeros',
    weight_regulariser=None
)
```

A regular densely-connected neural network layer.

`Dense` implements the operation `output = activation(dot(input, weights) + bias)` where `activation` is the element-wise activation function passed as the `activation` argument, `weights` is a weights matrix created by the layer, and `bias` is a bias vector created by the layer.

If the input to the layer has a rank greater than 2, then `Dense` computes the dot product between the `inputs` and `weights` along the last axis of the `inputs` and axis 0 of the `weights`.

### Parameters
> **units** : *int* \
The number of units in the output.

> **activation** : *str | Activation, optional* \
String identifier of an activation function or an activation function instance to be used by the layer, by default 'linear'.

> **weight_initialiser** : *str | Initialiser, optional* \
String identifier of an initialiser or an initialiser instance to be used for the layer's weight, by default 'glorot_uniform'.

> **bias_initialiser** : *str | Initialiser, optional* \
String identifier of an initialiser or an initialiser instance to be used for the layer's bias, by default 'zeros'.

> **weight_regulariser** : *Optional[str | Regulariser], optional* \
String identifier of a regulariser or a regulariser instance to be applied to the layer's weights. Defaults to None, which results in no regularisation being applied.

### `call` method
```py
Dense.call(inputs)
```

#### Parameters
> **inputs** : *NDArray* \
Input array with shape `(n_batches, ..., input_dim)`.

#### Returns
> **NDArray** \
Outputs of the layer with shape `(n_batches, ..., units)`.


### Example
```py
>>> layer = npai.nn.layers.Dense(4, 'relu', 'ones')
>>> inputs = np.arange(20).reshape((2, 10))
>>> outputs = layer(inputs)
>>> # The layer takes an input of size (2, 10) and produces an 
>>> # output of shape (2, 4), since the Dense layer has 4 units.
>>> outputs.shape
(2, 4)
```

## Conv2D
```py
numpyai.nn.layers.Conv2D(
    filters,
    kernel_size,
    strides=(1, 1),
    activation=None,
    kernel_initialiser='glorot_uniform',
    bias_initialiser='zeros',
    kernel_regulariser=None
)
```

A layer that performs spatial convolution over 2D data. It implements the operation `output = activation(conv2d(inputs, kernel) + bias)`.

This layer creates a set of kernels that are convolved with the layer input to produce its outputs.

### Parameters
> **filters** : *int* \
The amount of output filters in the convolution and therefore the dimensionality of the output space.

> **kernel_size** : *tuple[int, int]* \
Tuple of 2 integers specifying the height and width of the kernels.

> **strides** : *tuple[int, int], optional* \
Tuple of 2 integers specifying the strides of the convolution along the height and width.

> **activation** : *str | Activation, optional* \
String identifier of an activation function or an activation function instance to be used by the layer, by default 'linear'.

> **kernel_initialiser** : *str | Initialiser, optional* \
String identifier of an initialiser or an initialiser instance to be used for the layer's kernels, by default 'glorot_uniform'.

> **bias_initialiser** : *str | Initialiser, optional* \
String identifier of an initialiser or an initialiser instance to be used for the layer's bias, by default 'zeros'.

> **kernel_regulariser** : *Optional[str | Regulariser], optional* \
String identifier of a regulariser or a regulariser instance to be applied to the layer's kernels. Defaults to None, which results in no regularisation being applied.

### `call` method
```py
Conv2D.call(inputs)
```

#### Parameters
> **inputs** : *NDArray* \
Input array with shape `(batch_size, rows, cols, channels)`. If an array with shape `(batch_size, rows, cols)` is provided, a `channels` size of 1 is inferred.

#### Returns
> **NDArray** \
Outputs of the layer with shape `(batch_size, output_rows, output_cols, filters)`. The `rows` and `cols` values are changed depending on the `kernel_size` and `strides`.


### Example
```py
>>> # The inputs are 10 28x28 images with 3 channels for RGB.
>>> input_shape = (10, 28, 28, 3)
>>> inputs = np.random.normal(size=input_shape)
>>> layer = npai.nn.layers.Conv2D(16, (3, 3), activation='relu')
>>> outputs = layer(inputs)
>>> outputs.shape
(10, 26, 26, 16)
```


## MaxPooling2D
```py
numpyai.nn.layers.MaxPooling2D(
    pool_size=(2, 2), 
    strides=None
)
```

A layer that performs the max pooling operation for 2D spatial data. It downsamples the input along its height and width by taking the maximum value over an input window (of size defined by `pool_size`) for each channel of the input. The window is shifted by `strides` along each dimension.

### Parameters
> **pool_size** : *tuple[int, int], optional* \
Tuple of 2 integers specifying the height and width of the pooling window.

> **strides** : *Optional[tuple[int, int]], optional* \
Tuple of 2 integers specifying the strides of the pooling window along the height and width. If `strides` is None, it will default to `pool_size`.

### `call` method
```py
MaxPooling2D.call(inputs)
```

#### Parameters
> **inputs** : *NDArray* \
Input array with shape `(batch_size, rows, cols, channels)`. If an array with shape `(batch_size, rows, cols)` is provided, a `channels` size of 1 is inferred.

#### Returns
> **NDArray** \
Outputs of the layer with shape `(batch_size, output_rows, output_cols, channels)` or `(batch_size, output_rows, output_cols)`, depending on the dimensionality of the input. The `rows` and `cols` values are changed depending on the `pool_size` and `strides`.

### Example
```py
>>> inputs = np.array([[[1.0, 2.0, 3.0],
...                     [4.0, 5.0, 6.0],
...                     [7.0, 8.0, 9.0]]])
>>> layer = npai.nn.layers.MaxPooling2D(pool_size=(2, 2), strides=(1, 1))
>>> outputs = layer(inputs)
>>> outputs.shape
(1, 2, 2)
>>> outputs
array([[[5., 6.],
        [8., 9.]]])
```


## AveragePooling2D
```py
numpyai.nn.layers.AveragePooling2D(
    pool_size=(2, 2), 
    strides=None
)
```

A layer that performs the average pooling operation for 2D spatial data. It downsamples the input along its height and width by taking the average value over an input window (of size defined by `pool_size`) for each channel of the input. The window is shifted by `strides` along each dimension.

### Parameters
> **pool_size** : *tuple[int, int], optional* \
Tuple of 2 integers specifying the height and width of the pooling window.

> **strides** : *Optional[tuple[int, int]], optional* \
Tuple of 2 integers specifying the strides of the pooling window along the height and width. If `strides` is None, it will default to `pool_size`.

### `call` method
```py
AveragePooling2D.call(inputs)
```

#### Parameters
> **inputs** : *NDArray* \
Input array with shape `(batch_size, rows, cols, channels)`. If an array with shape `(batch_size, rows, cols)` is provided, a `channels` size of 1 is inferred.

#### Returns
> **NDArray** \
Outputs of the layer with shape `(batch_size, output_rows, output_cols, channels)` or `(batch_size, output_rows, output_cols)`, depending on the dimensionality of the input. The `rows` and `cols` values are changed depending on the `pool_size` and `strides`.


### Example
```py
>>> inputs = np.array([[[1.0, 2.0, 3.0],
...                     [4.0, 5.0, 6.0],
...                     [7.0, 8.0, 9.0]]])
>>> layer = npai.nn.layers.AveragePooling2D(pool_size=(2, 2), strides=(1, 1))
>>> outputs = layer(inputs)
>>> outputs.shape
(1, 2, 2)
>>> outputs
array([[[3., 4.],
        [6., 7.]]])
```

## Flatten
```py
numpyai.nn.layers.Flatten()
```

A layer that flattens the input without affecting the batch size.

### `call` method
```py
Flatten.call(inputs)
```

#### Parameters
> **inputs** : *NDArray* \
Input array with shape `(batch_size, ...)`.

#### Returns
> **NDArray** \
Outputs of the layer with shape `(batch_size, flattened_dims)`.

### Example
```py
>>> input_shape = (10, 28, 28, 3)
>>> inputs = np.random.normal(size=input_shape)
>>> layer = npai.nn.layers.Flatten()
>>> outputs = layer(inputs)
>>> outputs.shape
(10, 2352)
```

## Dropout
```py
numpyai.nn.layers.Dropout(rate)
```

A layer that applies dropout regularisation to the input. It randomly sets input units to 0 with a frequency of `rate` at each step during training, which helps prevent overfitting. Inputs not set to 0 are scaled up by `1 / (1 - rate)` such that the sum over all inputs is unchanged.


### Attributes
> **rate** : *float* \
Value between 0 and 1, the fraction of input units to drop.

### `call` method
```py
Dropout.call(inputs, training=False)
```

#### Parameters
> **inputs** : *NDArray* \
Input array with any shape.

> **training** : *bool, optional* \
Whether to call the layer in training or inference mode. Dropout is only applied when this is True, so that no values are dropped during inference.

#### Returns
> **NDArray** \
Outputs of the layer with the same shape as the input.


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
>>> layer = npai.nn.layers.Dropout(0.2)
>>> outputs = layer(inputs, training=True)
>>> outputs
array([[ 0. ,  1.25],
       [ 2.5,  3.75],
       [ 0. ,  6.25],
       [ 7.5,  8.75],
       [10. , 11.25]])
```
