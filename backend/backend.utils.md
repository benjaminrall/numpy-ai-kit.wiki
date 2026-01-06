# Utils

Universal backend utility functions.

## `epsilon` method
```py
pyai.backend.epsilon()
```

Returns the small constant used for numerical stability.

## `epsilon_clip` method
```py
pyai.backend.epsilon_clip(x)
``` 

Performs element-wise value clipping to the range [epsilon, 1 - epsilon].

### Arguments
- **x**: Numpy array to be clipped.

## `normalise_subarrays` method
```py
pyai.backend.normalise_subarrays(x)
```

Normalises subarrays along the last dimension of the input so that they each sum to one.

### Arguments
- **x**: Numpy array to be normalised.

## `one_hot_encode` method
```py
pyai.backend.one_hot_encode(x, classes=-1)
```

Performs one-hot encoding on an input array with a given number of classes.

### Arguments
- **x**: Numpy array to be encoded.
- **classes**: Integer. The number of classes. If `classes` is -1 or is invalid, then it is automatically recalculated as `max(x) + 1`.

### Returns
Numpy array. The result of performing one-hot encoding on the input.

## `dilate` method
```py
pyai.backend.dilate(x, dilation_factor)
```

Dilates an array by inserting gaps between its rows and columns.

### Arguments
- **x**: Numpy array with shape `(batches, rows, cols, ...)`.
- **dilation_factor**: Tuple of 2 integers. The factors by which to dilate the array in each direction.

### Returns
The dilated Numpy array.