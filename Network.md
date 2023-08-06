```py
pyai.nn.Network(layers=None)
```

A neural network model consisting of a linear stack of layers through which data is passed. It is the heart of all PyAI neural networks, and can be greatly customised and used for a vast amount of classification tasks.

To create a model, you can either pass a list of layer instances to the constructor or you can add them to an existing `Network` instance using the `add` method.

### Example MNIST convnet with PyAI
```py
import pyai
from pyai.backend import one_hot_encode
from pyai.nn.layers import Conv2D, MaxPooling2D, Flatten, Dropout, Dense

# Sets data parameters
num_classes = 10
input_shape = (28, 28, 1)

# Using Keras to load the MNIST dataset
from keras.datasets import mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Scale images to [0, 1] range
x_train = x_train / 255
x_test = x_test / 255

# Performs one-hot encoding on class labels
y_train = one_hot_encode(y_train, num_classes)
y_test = one_hot_encode(y_test, num_classes)

# Creates the network
network = pyai.nn.Network([
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(),
    Flatten(),
    Dropout(0.5),
    Dense(10, activation='softmax')
])

# Builds and compiles the network
network.build(input_shape)
network.compile(optimiser='adam', loss='categorical_crossentropy')

# Prints a summary of the network before training
network.summary()

# Trains the network
batch_size = 128
epochs = 15
network.fit(x_train, y_train, batch_size, epochs, validation_split=0.1)

# Evaluates and saves the trained network
network.evaluate(x_test, y_test)
network.save('mnist_network.pyai')
```

This network achieves ~99% test accuracy on MNIST.

### Arguments
- **layers**: A list of `Layer` instances. The initial layers added to the network.

## `add` method
```py
Network.add(layer)
```

Adds a layer instance on top of the layer stack.

### Arguments
- **layer**: A layer instance.

### Raises:
- **TypeError**: If `layer` is not a layer instance.

## `pop` method
```py
Network.pop()
```

Removes the last layer in the network.

### Raises
- **IndexError**: If there are no layers in the model.

## `get_layer` method
```py
Network.get_layer(index)
```

Retrieves a layer based on its index.

### Arguments
- **index**: Integer. Index of the layer to retrieve.

### Raises
- **IndexError**: If the index is out of range.

### Returns
The layer instance at the given index.

## `build` method
```py
Network.build(input_shape)
```

Builds the network based on the given input shape.

### Arguments
- **input_shape**: The shape of the input to the network.

## `compile` method
```py
Network.compile(optimiser='rmsprop', loss='categorical_crossentropy')
```

Configures the network for training.

### Arguments
- **optimiser**: Name of an optimiser or an optimiser instance.
- **loss**: Name of a loss function or a loss function instance.

## `call` method
```py
Network.call(inputs)
```

Calls the network on a given set of inputs.

### Arguments
- **inputs**: An N-D array of inputs for the network with the shape of `(batches, ...)`

### Returns
The outputs for the network after feeding the inputs forward through it.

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

### Arguments
- **x**: An N-D array. The input data.
- **y**: An N-D array. The target data to train the network on.
- **batch_size**: Integer. The number of samples per gradient update.
- **epochs**: Integer. The number of epochs to train the network
- **verbose**: Boolean. Whether to train the network verbosely. When `True`, a progress bar is displayed and the loss and accuracy of testing the network is shown after each epoch.
- **validation_split**: A float between 0 and 1. The fraction of the data to be used as validation data. The network will set apart this fraction of the training data, will not train on it, and will evaluate the loss and accuracy on it at the end of each epoch. The validation data is selected from the last samples in the `x` and `y` data provided, before shuffling.
- **validation_data**: A tuple (x, y) containing validation data on which to evaluate the loss and accuracy at the end of each epoch. The model will not be trained on this data. `validation_data` will override `validation_split`.
- **shuffle**: Boolean. Whether to shuffle the training data before each epoch.

## `evaluate_loss` method
```py
Network.evaluate_loss(x, y)
```

Returns the loss of the network for a given set of inputs and outputs.

### Arguments
- **x**: A Numpy array. The inputs to evaluate the network with.
- **y**: A Numpy array. The target outputsn to evaluate the network with.

### Returns
A float value. The total loss of the network.

## `evaluate_accuracy` method
```py
Network.evaluate_accuracy(x, y)
```

Returns the accuracy of the network for a given set of inputs and outputs.

### Arguments
- **x**: A Numpy array. The inputs to evaluate the network with.
- **y**: A Numpy array. The target outputsn to evaluate the network with.

### Returns
A float value. The accuracy of the network for all given inputs and outputs.

## `evaluate` method
```py
Network.evaluate(x, y, batch_size=32, verbose=True)
```

Returns the loss and accuracy of the network for a given set of inputs and outputs.
Computation is done in batches.

### Arguments
- **x**: A Numpy array. The inputs to evaluate the network with.
- **y**: A Numpy array. The target outputsn to evaluate the network with.
- **batch_size**: Integer. The number of samples per batch of computation.
- **verbose**: Boolean. Whether to evalute the network verbosely. If `True`, a progress bar and the final evaluation metrics are displayed.

### Returns
A tuple containing the loss and accuracy of the network: `(loss, accuracy)`

## `predict` method
```py
Network.predict(x, batch_size=32, verbose=True)
```

Generates output predictions for a set of inputs.
Computation is done in batches. This method is designed for batch processing of large inputs. For small numbers of inputs, directly use `call()` for faster execution.

### Arguments
- **x**: A Numpy array. The inputs to predict using the network.
- **batch_size**: Integer. The number of samples per batch.
- **verbose**: Boolean. Whether to predict verbosely. If `True`, a progress bar is displayed.

### Returns
A Numpy array containing the network's predictions.

## `penalty` method
```py
Network.penalty()
```

Calculates the total regularisation penalty of all layers in the network.

### Returns
A float value. The network's total regularisation penalty.

## `summary` method
```py
Network.summary()
```

Prints a string summary of the network.

The summary displays a table showing each layer's type, output shape, and trainable parameter number. It also displays the total number of trainable parameters in the network.

### Raises
- **ValueError**: If `summary` is called before the network is built.

## `save` method
```py
Network.save(filepath)
```

Serialises and saves a network.

### Arguments
- **filepath**: String. Path to the location at which the network will be saved. Networks must be saved in a file with the `.pyai` extension.

## `load` method
```py
Network.load(filepath)
```

Loads and deserialises a network.

### Arguments
- **filepath**: String. Path to the saved network. Must be a file with the `.pyai` extension.

### Raises
- **OSError**: If the file cannot be loaded correctly.

### Returns
The `Network` instance the was saved at the specified path.

## `get_variables` method
```py
Network.get_variables()
```

Retrieves the variables of all layers in the network.

### Returns
A list containing each layer's `variables` in sequence.

## `set_variables` method
```py
Network.set_variables(variables)
```

Sets the variables of the network from a list of layer variables.

### Arguments
- **variables**: A list containing valid layer variables for the network.

### Raises
- **ValueError**: If the length of the variables doesn't match the amount of layers in the network.

## `save_variables` method
```py
Network.save_variables(filepath)
```

Serialises and saves a network's variables.

### Arguments
- **filepath**: String. Path to the location at which the variables will be saved. Variables must be saved in a file with the `.vars` extension.

## `load_variables` method
```py
Network.load_variables(filepath)
```

Loads and deserialises a network's variables.

### Arguments
- **filepath**: String. Path to the saved variables. Must be a file with the `.vars` extension.

### Raises
- **OSError**: If the file cannot be loaded correctly.