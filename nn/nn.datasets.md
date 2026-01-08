[⬅️ Back to Neural Networks](nn)

# Datasets

```py
numpyai.nn.datasets
```

The datasets module provides loaders for several standard sample datasets, allowing for easy testing and benchmarking of neural network architectures.

Datasets consist of training and testing inputs and target outputs, which can be loaded by using the `load_data` method on a specific type of dataset:

```py
from numpyai.nn.datasets import Dataset, MNIST

(x_train, y_train), (x_test, y_test) = MNIST.load_data()
```

They can also be loaded using their string identifiers with the `load` method:

```py
(x_train, y_train), (x_test, y_test) = Dataset.load('mnist')
```

## Dataset Base Class

```py
numpyai.nn.datasets.Dataset()
```

Abstract base class from which all neural network datasets inherit.

### Attributes

> **identifier** : *str* \
The dataset's string identifier.

### `load` static method
```py
Dataset.load(dataset, path=None)
```

Loads data from the specified dataset, optionally passing through a path.

#### Parameters
> **dataset** : *str* \
String identifier of the dataset to be loaded.

> **path** : *Optional[str], optional* \
Path to be passed through to the dataset's `load_data` method, by default None, which results in the dataset's default path value being used.

#### Returns
> **tuple[tuple[NDArray, NDArray], tuple[NDArray, NDArray]]** \
Tuple of arrays: `(x_train, y_train), (x_test, y_test)`.

## MNIST

```py
numpyai.nn.datasets.MNIST()
```

MNIST handwritten digits dataset.

### `load_data` static method
```py
MNIST.load_data(path='mnist.npz')
```

Loads the MNIST dataset.

This is a dataset of 60000 28x28 grayscale images of the 10 digits,
along with a test set of 10000 images.
More info can be found on the 
[MNIST homepage](http://yann.lecun.com/exdb/mnist/).

#### Parameters
> **path** : *str, optional* \
Path at which the dataset will be locally cached (relative to ~/.numpyai/datasets), by default `'mnist.npz'`

#### Returns
> **tuple[tuple[NDArray, NDArray], tuple[NDArray, NDArray]]** \
Tuple of arrays: `(x_train, y_train), (x_test, y_test)`. \
\
**x_train** : *NDArray[uint8]* \
Array of grayscale image data with shape
`(60000, 28, 28)`, containing the training data. Pixel values range
from 0 to 255. \
\
**y_train** : *NDArray[uint8]* \
 Array of digit labels (integers in range 0-9)
with shape `(60000,)` for the training data. \
\
**x_test** : *NDArray[uint8]* \
 Array of grayscale image data with shapes
`(10000, 28, 28)`, containing the test data. Pixel values range
from 0 to 255. \
\
**y_test** : *NDArray[uint8]* \
 Array of digit labels (integers in range 0-9)
with shape `(10000,)` for the test data.

### License

Yann LeCun and Corinna Cortes hold the copyright of MNIST dataset,
which is a derivative work from original NIST datasets.
MNIST dataset is made available under the terms of the
[Creative Commons Attribution-Share Alike 3.0 license](https://creativecommons.org/licenses/by-sa/3.0/).