[⬅️ Back to Neural Networks](nn)

# Network Class

```py
numpyai.nn.Network(layers=[])
```

A sequential neural network model consisting of a linear stack of layers through which data is passed. This is the only type of network currently supported by Numpy AI, but it can still be greatly customised and used for a vast number of tasks.

To construct a model, you can either pass a list of layer instances to the constructor or you can add them to an existing `Network` instance using the `add` method.

### Parameters

> **layers** : *list[Layer], optional* \
Initial list of layers to add to the network. Defaults to an empty list.

### Attributes

> **layers** : *list[Layer]* \
List of the network's layers.

> **optimiser** : *Optional[Optimiser]* \
The optimiser to be used for training. Initialised as None until the model is compiled.

> **loss** : *Optional[Loss]* \
The loss function to be used for training. Initialised as None until the model is compiled.

> **metrics** : *list[Metric | Callable]* \
List of metrics to be evaluated by the model during training and testing. Initialised as an empty list until the model is compiled.

> **input_shape** : *tuple[int, ...]* \
The shape of the input data the network expects. Only valid after the network has been built.

> **output_shape** : *tuple[int, ...]* \
The shape of the output data produced by the network. Only valid after the network has been built.

> **built** : *bool* \
Whether the network's layers have been initialised with weights based on an input shape.

> **compiled** : *bool* \
Whether the network has been configured with an optimiser and loss function, and is therefore ready to train.

### Example MNIST convolutional network
```py
import numpyai as npai
from numpyai.backend import one_hot_encode
from numpyai.nn.layers import Conv2D, MaxPooling2D, Flatten, Dropout, Dense
from numpyai.nn.datasets import MNIST

# Sets data parameters
num_classes = 10
input_shape = (28, 28, 1)

# Loads MNIST sample dataset 
(x_train, y_train), (x_test, y_test) = MNIST.load_data()

# Scale images to [0, 1] range
x_train = x_train / 255
x_test = x_test / 255

# Performs one-hot encoding on class labels
y_train = one_hot_encode(y_train, num_classes)
y_test = one_hot_encode(y_test, num_classes)

# Creates the network
network = npai.nn.Network([
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(),
    Flatten(),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

# Builds and compiles the network
network.build(input_shape)
network.compile(
    optimiser='adam', 
    loss='categorical_crossentropy', 
    metrics=['categorical_accuracy']
)

# Prints a summary of the network before training
network.summary()

# Trains the network
batch_size = 128
epochs = 15
network.fit(x_train, y_train, batch_size, epochs, validation_split=0.1)

# Evaluates and saves the trained network
network.evaluate(x_test, y_test)
network.save('mnist_network.npai')
```

This network achieves ~99% test accuracy on MNIST.

## `add` method
```py
Network.add(layer)
```

Adds a layer instance on top of the network's layer stack.

### Parameters
> **layer** : *Layer* \
Layer instance to be added to the network.

## `pop` method
```py
Network.pop()
```

Removes and returns the last layer in the network.

### Returns
> **Optional[Layer]** \
The removed layer or None if the network was empty.

## `get_layer` method
```py
Network.get_layer(index)
```

Retrieves a layer from the network based on its index.

### Parameters
> **index** : *int* \
Index of the layer to retrieve.

### Returns
> **Optional[Layer]** \
The Layer instance at the given index or None if the index was out of range.

## `build` method
```py
Network.build(input_shape)
```

Builds the network based on the given input shape.

### Parameters
> **input_shape** : *tuple[int, ...]* \
The shape of the input to the network.
Should not include the batch dimension.

### Returns
> **tuple[int, ...]** \
The output shape of the network.

## `compile` method
```py
Network.compile(
    optimiser='rmsprop', 
    loss='categorical_crossentropy'
    metrics=[]
)
```

Configures the network for training.

### Parameters
> **optimiser** : *str | Optimiser, optional* \
String identifier of an optimiser or an optimiser instance, by default 'rmsprop'.

> **loss** : *str | Loss, optional* \
String identifier of a loss function or a loss function instance, by default 'categorical_crossentropy'.

> **metrics** : *list[str | Metric | Callable], optional* \
List of metric string identifiers, metric instances, or arbitrary metric functions to be used when evaluating the network, by default an empty list. Metric functions should be of the form: `(output: NDArray, target: NDArray) -> float`.

## `call` method
```py
Network.call(inputs, **kwargs)
```

Calls the network on a given set of inputs.

### Parameters
> **inputs** : *NDArray* \
Input data with shape `(n_batches, *input_shape)`.

> **\*\*kwargs** : *dict, optional* \
Additional keyword arguments to be passed to the `call` method of all layers in the network. For example, the `training` argument (boolean) is used to allow different behaviour during training and inference in dropout layers.

### Returns
> **NDArray** \
Outputs of the network with shape `(n_batches, *output_shape)`.

## `fit` method
```py
Network.fit(
    x,
    y,
    batch_size=32,
    epochs=1,
    verbose=True,
    validation_split=0,
    validation_data=None,
    shuffle=True
)
```

Trains the network for a fixed number of epochs.

### Parameters
> **x** : *NDArray* \
Input data with shape `(n_batches, *input_shape)`.

> **y** : *NDArray* \
Target output data with shape `(n_batches, *output_shape)`.

> **batch_size** : *int, optional* \
Number of samples used per gradient update, by default 32.

> **epochs** : *int, optional* \
Number of epochs to train the network, by default 1.

> **verbose** : *bool, optional* \
Whether to train the network verbosely (with a progress bar), by default True.

> **validation_split** : *float, optional* \
Fraction of the training data to be used as validation data, by default 0.

> **validation_data** : *Optional[tuple[NDArray, NDArray]], optional* \
Additional validation data in the form (val_x, val_y), by default None.

> **shuffle** : *bool, optional* \
Whether to shuffle the training data before each epoch, by default True.

## `evaluate` method
```py
Network.evaluate(x, y, batch_size=32, verbose=True)
```

Evaluates the performance of the network using its loss and metrics.

### Parameters
> **x** : *NDArray* \
Input data with shape `(n_batches, *input_shape)`.

> **y** : *NDArray* \
Target output data with shape `(n_batches, *output_shape)`.

> **batch_size** : *int, optional* \
Number of samples used per computation batch, by default 32.

> **verbose** : *bool, optional* \
Whether to evaluate the network verbosely (with a progress bar), by default True.

### Returns
> **dict[str, float]**\
A dictionary mapping metric string identifiers to their evaluated values.

### Raises
> **RuntimeError** \
If the network has not yet been compiled.

## `predict` method
```py
Network.predict(x, batch_size=32, verbose=True)
```

Generates output predictions for a set of inputs.

This method is designed for batched processing of large inputs. For small numbers of inputs, directly use `call` for faster execution.

### Parameters
> **x** : *NDArray* \
Input data with shape `(n_batches, *input_shape)`.

> **batch_size** : *int, optional* \
Number of samples used per computation batch, by default 32.

> **verbose** : *bool, optional* \
Whether to predict verbosely (with a progress bar), by default True.

### Returns
> **NDArray**\
Outputs of the network with shape `(n_batches, *output_shape)`.

## `penalty` method
```py
Network.penalty()
```

Calculates the sum of the regularisation penalties of all layers in the network.

### Returns
> **float**\
The network's total regularisation penalty.

## `summary` method
```py
Network.summary()
```

Prints a string summary of the network.

The summary displays a table showing each layer's type, output shape, and trainable parameter number. It also displays the total number of trainable parameters in the network.

### Raises
> **RuntimeError** \
If the network has not yet been built.

## `save` method
```py
Network.save(filepath)
```

Serialises and saves a network.

### Parameters
> **filepath** : *str* \
Path to the location at which the network will be saved.
Must have the `.npai` extension.

## `load` method
```py
Network.load(filepath)
```

Loads and deserialises a network.

### Parameters
> **filepath** : *str* \
Path to the saved network.
Must be a file with the `.npai` extension.

### Returns
> **Network** \
Network instance loaded from the file.

### Raises
> **OSError** \
If the file cannot be loaded correctly.

## `get_variables` method
```py
Network.get_variables()
```

Retrieves the variables of all layers in the network.

### Returns
> **list[list[NDArray]]** \
A list containing the variables of each layer.

## `set_variables` method
```py
Network.set_variables(variables)
```

Sets the variables of all layers in the network from a list.

### Parameters
> **variables** : *list[list[NDArray]]* \
A list containing the variables of each layer.

### Raises
> **ValueError** \
If the provided variables don't match the network's specification.

## `save_variables` method
```py
Network.save_variables(filepath)
```

Serialises and saves a network's variables.

### Parameters
> **filepath** : *str* \
Path to the location at which the variables will be saved.
Must have the `.npaiw` extension.

## `load_variables` method
```py
Network.load_variables(filepath)
```

Loads and deserialises a network's variables.

### Parameters
> **filepath** : *str* \
Path to the saved variables.
Must be a file with the `.npaiw` extension.

### Raises
> **OSError** \
If the file cannot be loaded correctly.
