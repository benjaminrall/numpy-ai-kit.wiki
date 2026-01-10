[⬅️ Back to Neural Networks](nn)

# Initialisers

```py
numpyai.nn.initialisers
```

Initialisers define how the initial values of layer variables are set when creating a neural network.

Initialiser instances can be passed to layers as arguments. The names of initialiser parameters are layer-specific.
For example, the `Dense` layer uses `weight_initialiser` and `bias_initialiser`:

```py
from numpyai.nn.layers import Dense
from numpyai.nn.initialisers import GlorotUniform, Zeros

layer = Dense(
    units=32,
    weight_initialiser=GlorotUniform(),
    bias_initialiser=Zeros()
)
```

Initialisers can also be passed as parameters using their string identifiers:

```py
layer = Dense(
    units=32,
    weight_initialiser='glorot_uniform',
    bias_initialiser='zeros'
)
```

All initialiser instances are callable, taking a tuple defining the shape of the output as a parameter and returning an initialised array.


## Initialiser Base Class

```py
numpyai.nn.initialisers.Initialiser()
```

Abstract base class from which all neural network initialisers inherit.

### Attributes

> **identifier** : *str* \
The initialiser's string identifier.

### `call` method
```py
Initialiser.call(shape)
```

Returns an array of the given shape filled with values from the initaliser.

#### Parameters
> **shape** : *tuple[int, ...]* \
The shape of the output array.

#### Returns
> **NDArray** \
An array filled with values from the initialiser.

## Zeros
```py
numpyai.nn.initialisers.Zeros()
```

Initialiser that generates arrays filled with zeros.

### Example
```py
>>> initialiser = npai.nn.initialisers.Zeros()
>>> initialiser((2, 2))
array([[0., 0.],
       [0., 0.]])
```

## Ones
```py
numpyai.nn.initialisers.Ones()
```

Initialiser that generates arrays filled with ones.

### Example
```py
>>> initialiser = npai.nn.initialisers.Ones()
>>> initialiser((2, 2))
array([[1., 1.],
       [1., 1.]])
```

## Constant
```py
numpyai.nn.initialisers.Constant(value=0)
```

Initialiser that generates arrays filled with a constant value.

### Parameters
> **value** : *float, optional*
Constant value to be used for initialisation, by default 0.

### Example
```py
>>> initialiser = npai.nn.initialisers.Constant(3)
>>> initialiser((2, 2))
array([[3., 3.],
       [3., 3.]])
```


## GlorotUniform
```py
numpyai.nn.initialisers.GlorotUniform()
```

Glorot uniform initialiser, also called the Xavier uniform initialiser.

Draws samples from a uniform distribution within `[-limit, limit]`, where `limit = sqrt(6 / (fan_in + fan_out))` (`fan_in` is the number of input units in the weight array and `fan_out` is the number of output units).

### Example
```py
>>> np.random.seed(0)
>>> initialiser = npai.nn.initialisers.GlorotUniform()
>>> initialiser((2, 2))
array([[0.11956818, 0.52710415],
       [0.25171784, 0.1099409 ]])
```

## GlorotNormal
```py
numpyai.nn.initialisers.GlorotNormal()
```

Glorot normal initialiser, also called the Xavier normal initialiser.

Draws samples from a normal distribution centred on 0 with `stddev = sqrt(2 / (fan_in + fan_out))` where `fan_in` is the number of input units in the weight array and `fan_out` is the number of output units.

### Example
```py
>>> np.random.seed(0)
>>> initialiser = npai.nn.initialisers.GlorotNormal()
>>> initialiser((2, 2))
array([[1.24737338, 0.28295388],
       [0.69207227, 1.58455078]])
```

## HeUniform
```py
numpyai.nn.initialisers.HeUniform()
```

He uniform variance scaling initialiser.

Draws samples from a uniform distribution within `[-limit, limit]`, where `limit = sqrt(6 / fan_in)` (`fan_in` is the number of input units in the weight array).

### Example
```py
>>> np.random.seed(0)
>>> initialiser = npai.nn.initialisers.HeUniform()
>>> initialiser((2, 2))
array([[0.16909494, 0.74543783],
       [0.35598278, 0.15547991]])
```

## HeNormal
```py
numpyai.nn.initialisers.HeNormal()
```

He normal initialiser.

Draws samples from a normal distribution centred on 0 with `stddev = sqrt(2 / fan_in)` where `fan_in` is the number of input units in the weight array.

### Example
```py
>>> np.random.seed(0)
>>> initialiser = npai.nn.initialisers.HeNormal()
>>> initialiser((2, 2))
array([[1.76405235, 0.40015721],
       [0.97873798, 2.2408932 ]])
```

## RandomUniform
```py
numpyai.nn.initialisers.RandomUniform(low=-0.05, high=0.05)
```

Initialiser that generates arrays from a uniform distribution.

### Parameters
> **low** : *float, optional* \
Lower bound of the range of random values to generate (inclusive).

> **high** : *float, optional* \
Upper bound of the range of random values to generate (exclusive).

### Example
```py
>>> np.random.seed(0)
>>> initialiser = npai.nn.initialisers.RandomUniform(0, 1)
>>> initialiser((2, 2))
array([[0.5488135 , 0.71518937],
       [0.60276338, 0.54488318]])
```

## RandomNormal
```py
numpyai.nn.initialisers.RandomNormal(mean=0.0, stddev=0.05)
```

Initialiser that generates arrays from a normal distribution.

### Parameters
> **mean** : *float, optional* \
Mean of the random values to generate.

> **stddev** : *float, optional* \
Standard deviation of the random values to generate.

### Example
```py
>>> np.random.seed(0)
>>> initialiser = npai.nn.initialisers.RandomNormal(0, 1)
>>> initialiser((2, 2))
array([[1.76405235, 0.40015721],
       [0.97873798, 2.2408932 ]])
```
