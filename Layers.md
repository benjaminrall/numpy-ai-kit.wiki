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
[np.array(shape=(20, 10), dtype=float64), np.array(shape=(10,), dtype=float64)]
```

## Activation

## Dense

## Conv2D

## MaxPooling2D

## AveragePooling2D

## Flatten

## Dropout