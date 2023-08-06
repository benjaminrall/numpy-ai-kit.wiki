A neural network model consisting of a linear stack of layers through which data is passed. It is the heart of all PyAI neural networks, and can be greatly customised and used for a vast amount of classification tasks.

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
- **verbose**: Boolean. Whether to train the network verbosely. When `True`, a progress bar is displayed and the loss and accuracy of testing the network after each epoch is shown.
- **validation_split**: A float between 0 and 1. The fraction of the data to be used as validation data. The network will set apart this fraction of the training data, will not train on it, and will evaluate the loss and accuracy on it at the end of each epoch. The validation data is selected from the last samples in the `x` and `y` data provided, before shuffling.
- **validation_data**: A tuple (x, y) containing validation data on which to evaluate the loss and accuracy at the end of each epoch. The model will not be trained on this data. `validation_data` will override `validation_split`.
- **shuffle**: Boolean. Whether to shuffle the training data before each epoch.

## `evaluate_loss` method
## `evaluate_accuracy` method
## `evaluate` method
## `predict` method
## `penalty` method
## `summary` method
## `save` method
## `load` method
## `get_variables` method
## `set_variables` method
## `save_variables` method