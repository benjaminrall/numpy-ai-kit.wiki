[⬅️ Back to Neural Networks](nn)

# Optimisers

```py
numpyai.nn.optimisers
```

Optimisers implement algorithms responsible for updating a network's trainable variables (such as weights and biases) based on the gradients calculated during backpropagation. They define the 'step' taken in the parameter space to minimise the loss function, attempting to converge to an effective solution as efficiently as possible.

Optimiser instances can be passed to the `compile` method of the `Network` class to set how the network is trained:

```py
network.compile(optimiser=npai.nn.optimisers.Adam())
```

They can also be passed using their string identifiers:

```py
network.compile(optimiser='adam')
```

All optimiser instances are callable, taking a TrainableLayer instance and a list of arrays as parameters. The TrainableLayer instance is used to store caches of that specific layer's previous gradients for use with certain optimisation algorithms, and each array in the list contains the gradients that correspond to some variable in the layer, in the same order in which they're returned by the `get_variables` method. It returns a list of arrays containing the optimised gradients to be applied to the variables.

## Optimiser Base Class

```py
numpyai.nn.optimisers.Optimiser()
```
Abstract base class from which all neural network optimisers inherit.

### Attributes

> **identifier** : *str* \
The optimiser's string identifier.

### `call` method
```py
Optimiser.call(layer, gradients)
```

Optimises the given gradients to be applied to the given layer.

#### Parameters
> **layer** : *TrainableLayer* \
The layer instance that the gradients will be applied to.

> **gradients** : *list[NDArray]* \
An array containing the gradients for each variable of the given layer.

#### Returns
> **list[NDArray]** \
The optimised gradients.


## SGD
```py
numpyai.nn.optimisers.SGD(eta=0.01, momentum=0.0, nesterov=False)
```

Optimiser that implements the stochastic gradient descent algorithm with momentum.

Update rule for parameter `w` with gradient `g` when `momentum` is 0:
```py
w = w - eta * g
```

Update rule when `momentum` is larger than 0:
```py
velocity = momentum * velocity - eta * g
w = w + velocity
```

When `nesterov=True`, this rule becomes:
```py
velocity = momentum * velocity - eta * g
w = w + momentum * velocity - eta * g
```

### Parameters
> **eta** : *float, optional* \
The learning rate.

> **momentum** : *float, optional* \
 Hyperparameter that accelerates gradient descent in the relevant direction and dampens oscillations. Defaults to 0.

> **nesterov** : *bool, optional* \
Whether to apply Nesterov momentum. Defaults to False.

## RMSprop
```py
numpyai.nn.optimisers.RMSprop(eta=0.001, rho=0.9)
```

Optimiser that implements the RMSprop algorithm.

RMSprop maintains a moving (discounted) average of the squares of gradients, and divides the gradient by the root of this average. This implementation of RMSprop uses plain momentum and not Nesterov momentum.

### Parameters
> **eta** : *float, optional* \
The initial value of the learning rate.

> **rho** : *float, optional* \
Discounting factor for old gradients.

## Adagrad
```py
numpyai.nn.optimisers.Adagrad(eta=0.01, initial_accumulator_value=0.1)
```

Optimiser that implements the Adagrad algorithm.

Adagrad is an optimiser with parameter-specific learning rates, which are adapted relative to how frequently a parameter gets updated during training. The more updates a parameter receives, the smaller the updates.

### Parameters
> **eta** : *float, optional* \
The initial value of the learning rate.

> **initial_accumulator_value** : *float, optional* \
Starting value for the accumulators (per-parameter momentum values). Must be non-negative.


## Adadelta
```py
numpyai.nn.optimisers.Adadelta(eta=1.0, rho=0.95)
```

Optimiser that implements the Adadelta algorithm.

Adadelta optimisation is a stochastic gradient descent method that is based on adaptive learning rate per dimension to address two drawbacks:
- The continual decay of learning rates throughout training.
- The need for a manually selected global learning rate.

Adadelta is a more robust extension of Adagrad that adapts learning rates based on a moving windows of gradient updates, instead of accumulating all past gradients. This way, Adadelta continues learning even when many updates have been done.

### Parameters
> **eta** : *float, optional* \
The initial value of the learning rate.

> **rho** : *float, optional* \
The decay rate.


## Adamax
```py
numpyai.nn.optimisers.Adamax(eta=0.001, beta_1=0.9, beta_2=0.999)
```

Optimiser that implements the Adamax algorithm.

Adamax, a variant of Adam based on the infinity norm, is a first-order gradient-based optimisation method. Due to its capabilitiy of adjusting the learning rate based on data characteristics, it is suited to learn time-variant process, e.g. speech data with dynamically changed noise conditions.

Initialisation:
```py
m = 0  # Initialise initial first moment vector
u = 0  # Initialise the exponentially weighted infinity norm
t = 0  # Initialise timestep
```

The update rule for parameter `w` with gradient `g` is as follows:
```py
t += 1
m = beta_1 * m + (1 - beta_1) * g
u = max(beta_2 * u, abs(g))
current_eta = eta / (1 - beta_1 ** t)
w = w - current_eta * m / (u + epsilon)
```

### Parameters
> **eta** : *float, optional* \
The learning rate.

> **beta_1** : *float, optional* \
The exponential decay rate for the 1st moment estimates.

> **beta_2** : *float, optional* \
The exponential decay rate for the exponentially weighted infinity norm.


## Adam
```py
numpyai.nn.optimisers.Adam(eta=0.001, beta_1=0.9, beta_2=0.999, bias_correction=True)
```

Optimiser that implements the Adam algorithm.

Adam optimisation is a stochastic gradient descent method that is based on adaptive estimation of first-order and second-order moments. It is computationally efficient, has little memory requirement, invariant to diagonal rescaling of gradients, and is well suited for problems that are large in terms of data/parameters.

### Parameters
> **eta** : *float, optional* \
The learning rate.

> **beta_1** : *float, optional* \
The exponential decay rate for the 1st moment estimates.

> **beta_2** : *float, optional* \
The exponential decay rate for the 2nd moment estimates.

> **bias_correction** : *bool, optional* \
Whether to use bias correction for the 1st and 2nd moment estimates.


## AdamW
```py
numpyai.nn.optimisers.AdamW(
    eta=0.001, weight_decay=0.004, beta_1=0.9, beta_2=0.999, bias_correction=True
)
```

Optimiser that implements the AdamW algorithm.

AdamW optimisation is a stochastic gradient descent method that is based on adaptive estimation of first-order and second-order moments with an added method to decay weights.

### Parameters
> **eta** : *float, optional* \
The learning rate.

> **weight_decay** : *float, optional* \
The weight decay rate.

> **beta_1** : *float, optional* \
The exponential decay rate for the 1st moment estimates.

> **beta_2** : *float, optional* \
The exponential decay rate for the 2nd moment estimates.

> **bias_correction** : *bool, optional* \
Whether to use bias correction for the 1st and 2nd moment estimates.


## Nadam
```py
numpyai.nn.optimisers.Nadam(eta=0.001, beta_1=0.9, beta_2=0.999, bias_correction=True)
```

Optimiser that implements the Nadam algorithm.

An adaptation of the Adam algorithm that uses Nesterov momentum.

### Parameters
> **eta** : *float, optional* \
The learning rate.

> **beta_1** : *float, optional* \
The exponential decay rate for the 1st moment estimates.

> **beta_2** : *float, optional* \
The exponential decay rate for the 2nd moment estimates.

> **bias_correction** : *bool, optional* \
Whether to use bias correction for the 1st and 2nd moment estimates.
