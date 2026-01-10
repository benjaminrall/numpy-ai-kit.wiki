[⬅️ Back to Home](Home)

# Neural Networks

```py
numpyai.nn
```

Neural networks are the foundational models of deep learning, represented as a series of connected layers that perform mathematical transformations on their input data. Given a set of training data, these networks are optimised to minimise error, which improves their accuracy. They are particularly powerful for complex tasks such as image classification and regression, and Numpy AI provides a clear, high-level API for defining and using these architectures.

> ***Note:** Some descriptions and examples in this wiki are from the Keras API reference, since it contains succinct explanations of functions that act the same in both Keras and Numpy AI. The full Keras API reference can be found [here](https://keras.io/api/).*

## [Network Class](nn.Network)
* [add method](nn.Network#add-method)
* [pop method](nn.Network#pop-method)
* [get_layer method](nn.Network#get_layer-method)
* [build method](nn.Network#build-method)
* [compile method](nn.Network#compile-method)
* [call method](nn.Network#call-method)
* [fit method](nn.Network#fit-method)
* [evaluate method](nn.Network#evaluate-method)
* [predict method](nn.Network#predict-method)
* [penalty method](nn.Network#penalty-method)
* [summary method](nn.Network#summary-method)
* [save method](nn.Network#save-method)
* [load method](nn.Network#load-method)
* [get_variables method](nn.Network#get_variables-method)
* [set_variables method](nn.Network#set_variables-method)
* [save_variables method](nn.Network#save_variables-method)
* [load_variables method](nn.Network#load_variables-method)

## [Activations](nn.activations)
* [Activation Base Class](nn.activations#activation-base-class)
* [Linear](nn.activations#linear)
* [Sigmoid](nn.activations#sigmoid)
* [Tanh](nn.activations#tanh)
* [ReLU](nn.activations#relu)
* [Leaky ReLU](nn.activations#leaky-relu)
* [Softmax](nn.activations#softmax)

## [Backend](nn.backend)
* [Activations](nn.backend#activations)
* [Losses](nn.backend#losses)
* [Regularisers](nn.backend#regularisers)

## [Datasets](nn.datasets)
* [Dataset Base Class](nn.datasets#dataset-base-class)
* [MNIST](nn.datasets#mnist)

## [Initialisers](nn.initialisers)
* [Initialiser Base Class](nn.initialisers#initialiser-base-class)
* [Zeros](nn.initialisers#zeros)
* [Ones](nn.initialisers#ones)
* [Constant](nn.initialisers#constant)
* [GlorotUniform](nn.initialisers#glorotuniform)
* [GlorotNormal](nn.initialisers#glorotnormal)
* [HeUniform](nn.initialisers#heuniform)
* [HeNormal](nn.initialisers#henormal)
* [RandomUniform](nn.initialisers#randomuniform)
* [RandomNormal](nn.initialisers#randomnormal)

## [Layers](nn.layers)
* [Layer Base Class](nn.layers#layer-base-class)
* [Trainable Layer Base Class](nn.layers#trainable-layer-base-class)
* [Dense](nn.layers#dense)
* [Conv2D](nn.layers#conv2d)
* [MaxPooling2D](nn.layers#maxpooling2d)
* [AveragePooling2D](nn.layers#averagepooling2d)
* [Flatten](nn.layers#flatten)
* [Dropout](nn.layers#dropout)

## [Losses](nn.losses)
* [Loss Base Class](nn.losses#loss-base-class)
* [MeanAbsoluteError](nn.losses#meanabsoluteerror)
* [MeanSquaredError](nn.losses#meansquarederror)
* [BinaryCrossentropy](nn.losses#binarycrossentropy)
* [CategoricalCrossentropy](nn.losses#categoricalcrossentropy)

## [Metrics](nn.metrics)
* [Metric Base Class](nn.metrics#metric-base-class)
* [Accuracy](nn.metrics#accuracy)
* [BinaryAccuracy](nn.metrics#binaryaccuracy)
* [CategoricalAccuracy](nn.metrics#categoricalaccuracy)
* [BinaryCrossentropy](nn.metrics#binarycrossentropy)
* [CategoricalCrossentropy](nn.metrics#categoricalcrossentropy)
* [MeanSquaredError](nn.metrics#meansquarederror)
* [RootMeanSquaredError](nn.metrics#rootmeansquarederror)
* [MeanAbsoluteError](nn.metrics#meanabsoluteerror)

## [Optimisers](nn.optimisers)
* [SGD](nn.optimisers#sgd)
* [RMSprop](nn.optimisers#rmsprop)
* [Adadelta](nn.optimisers#adadelta)
* [Adagrad](nn.optimisers#adagrad)
* [Adamax](nn.optimisers#adamax)
* [Adam](nn.optimisers#adam)
* [AdamW](nn.optimisers#adamw)
* [Nadam](nn.optimisers#nadam)

## [Regularisers](nn.regularisers)
* [Regulariser Base Class](nn.regularisers#regulariser-base-class)
* [L1](nn.regularisers#l1)
* [L2](nn.regularisers#l2)
* [L1L2](nn.regularisers#l1l2)
