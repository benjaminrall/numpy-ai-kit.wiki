Optimisers are used to optimise the application of gradients to layer variables during the training process of a network. They are passed as a parameter to the `compile` method of the `Network` class to determine how the network is trained.

```py
network.compile(optimiser=pyai.nn.optimisers.Adam())
```

All built-in optimisers can also be passed using their string identifiers:

```py
network.compile(optimiser='adam')
```

An optimiser instance is callable, taking a Layer instance and a list of Numpy arrays as parameters. The Layer instance is used to store a cache of that specific layer's previous gradients for use with certain optimisation algorithms, and each Numpy array in the list contains the gradients that correspond to a specific variable in the layer, in the same order in which they're listed in the `variables` attribute. It returns a list of Numpy containing the optimised gradients.

## SGD
```py
pyai.nn.optimisers.SGD(eta=0.01, momentum=0.0, nesterov=False)
```

Stochastic Gradient Descent (with momentum) optimiser.

Update rule for parameter `w` with gradient `g` when `momentum` is 0:
```py
w = w - eta * g
```

Update rule when `momentum` is larger than:
```py
velocity = momentum * velocity - eta * g
w = w + velocity
```

When `nesterov=True`, this rule becomes:
```py
velocity = momentum * velocity - eta * g
w = w + momentum * velocity - eta * g
```

### Arguments
- **eta**: A float value. The learning rate.
- **momentum**: A float hyperparameter >= 0 that accelerates gradient descent in the relevant direction and dampens oscillations.
- **nesterov**: Boolean. Whether to apply Nesterov momentum.

## RMSprop
```py
pyai.nn.optimisers.RMSprop(eta=0.001, rho=0.9)
```

Optimiser that implements the RMSprop algorithm.

RMSprop maintains a moving (discounted) average of the square of gradients, and divides the gradient by the root of this average. This implementation of RMSprop uses plain momentum and not Nesterov momentum.

### Arguments
- **eta**: A float value. The initial value of the learning rate.
- **rho**: A float value. Discounting factor for old gradients.

## Adadelta
```py
pyai.nn.optimisers.Adadelta(eta=1.0, rho=0.95)
```

Optimiser that implements the Adadelta algorithm.

Adadelta optimisation is a stochastic gradient descent method that is based on adaptive learning rate per dimension to address two drawbacks:
- The continual decay of learning rates throughout training.
- The need for a manually selected global learning rate.

Adadelta is a more robust extension of Adagrad that adapts learning rates based on a moving windows of gradient updates, instead of accumulating all past gradients. This way, Adadelta continues learning even when many updates have been done.

### Arguments
- **eta**: A float value. The initial value for the learning rate.
- **rho**: A float value. The decay rate.

## Adagrad
```py
pyai.nn.optimisers.Adagrad(eta=0.01, initial_accumulator_value=0.1)
```

Optimiser that implements the Adagrad algorithm.

Adagrad is an optimiser with parameter-specific learning rates, which are adapted relative to how frequently a parameter gets updated during training. The more updates a parameter receives, the smaller the updates.

### Arguments
- **eta**: A float value. The initial value for the learning rate.
- **initial_accumulator_value**: A float value. Starting value for the accumulators (per-parameter momentum values). Must be non-negative.

## Adamax
```py
pyai.nn.optimisers.Adamax(eta=0.001, beta_1=0.9, beta_2=0.999)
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

### Arguments
- **eta**: A float value. The learning rate.
- **beta_1**: A float value. The exponential decay rate for the 1st moment estimates.
- **beta_2**: A float value. The exponential decay rate for the exponentially weighted infinity norm.

## Adam
```py
pyai.nn.optimisers.Adam(eta=0.001, beta_1=0.9, beta_2=0.999, bias_correction=True)
```

Optimiser that implements the Adam algorithm.

Adam optimisation is a stochastic gradient descent method that is based on adaptive estimation of first-order and second-order moments. It is computationally efficient, has little memory requirement, invariant to diagonal rescaling of gradients, and is well suited for problems that are large in terms of data/parameters.

### Arguments
- **eta**: A float value. The learning rate.
- **beta_1**: A float value. The exponential decay rate for the 1st moment estimates.
- **beta_2**: A float value. The exponential decay rate for the 2nd moment estimates.
- **bias_correction**: Boolean. Whether to use bias correction for the 1st and 2nd moment estimates.

## AdamW
```py
pyai.nn.optimisers.AdamW(
    eta=0.001, weight_decay=0.004, beta_1=0.9, beta_2=0.999, bias_correction=True
)
```

Optimiser that implements the AdamW algorithm.

AdamW optimisation is a stochastic gradient descent method that is based on adaptive estimation of first-order and second-order moments with an added method to decay weights.

### Arguments
- **eta**: A float value. The learning rate.
- **weight_decay**: A float value. The weight decay rate.
- **beta_1**: A float value. The exponential decay rate for the 1st moment estimates.
- **beta_2**: A float value. The exponential decay rate for the 2nd moment estimates.
- **bias_correction**: Boolean. Whether to use bias correction for the 1st and 2nd moment estimates.

## Nadam
```py
pyai.nn.optimisers.Nadam(eta=0.001, beta_1=0.9, beta_2=0.999, bias_correction=True)
```

Optimiser that implements the Nadam algorithm.

An adaptation of the Adam algorithm that uses Nesterov momentum.

### Arguments
- **eta**: A float value. The learning rate.
- **beta_1**: A float value. The exponential decay rate for the 1st moment estimates.
- **beta_2**: A float value. The exponential decay rate for the 2nd moment estimates.
- **bias_correction**: Boolean. Whether to use bias correction for the 1st and 2nd moment estimates.