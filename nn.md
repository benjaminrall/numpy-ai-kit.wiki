# Neural Networks

Neural Networks are the foundational models of deep learning, represented as a series of connected layers that perform mathematical transformations on their input data. Given a set of training data, these networks are optimised to minimise error, thereby improving their accuracy. They are particularly powerful for complex tasks such as image classification and regression, and Numpy AI provides a clear, high-level API for defining and using these architectures.

> ***Note:** Some descriptions and examples in this wiki are from the Keras API reference, since it contains succinct explanations of functions that act the same in both Keras and Numpy AI. The full Keras API reference can be found [here](https://keras.io/api/).*

## [[Network|nn.Network]]
* [[add method|nn.Network#add-method]]
* [[pop method|nn.Network#pop-method]]
* [[get_layer method|nn.Network#get_layer-method]]
* [[build method|nn.Network#build-method]]
* [[compile method|nn.Network#compile-method]]
* [[call method|nn.Network|call-method]]
* [[fit method|nn.Network#fit-method]]
* [[evaluate method|nn.Network#evaluate-method]]
* [[predict method|nn.Network#predict-method]]
* [[penalty method|nn.Network#penalty-method]]
* [[summary method|nn.Network#summary-method]]
* [[save method|nn.Network#save-method]]
* [[load method|nn.Network#load-method]]
* [[get_variables method|nn.Network#get_variables-method]]
* [[set_variables method|nn.Network#set_variables-method]]
* [[save_variables method|nn.Network#save_variables-method]]
* [[load_variables method|nn.Network#load_variables-method]]

## [Layers](https://github.com/benjaminrall/pyai/wiki/Layers)
* [Activation](https://github.com/benjaminrall/pyai/wiki/Layers#activation)
* [Dense](https://github.com/benjaminrall/pyai/wiki/Layers#dense)
* [Conv2D](https://github.com/benjaminrall/pyai/wiki/Layers#conv2d)
* [MaxPooling2D](https://github.com/benjaminrall/pyai/wiki/Layers#maxpooling2d)
* [AveragePooling2D](https://github.com/benjaminrall/pyai/wiki/Layers#averagepooling2d)
* [Flatten](https://github.com/benjaminrall/pyai/wiki/Layers#flatten)
* [Dropout](https://github.com/benjaminrall/pyai/wiki/Layers#dropout)
## [Initialisers](https://github.com/benjaminrall/pyai/wiki/Initialisers)
* [Zeros](https://github.com/benjaminrall/pyai/wiki/Initialisers#zeros)
* [Ones](https://github.com/benjaminrall/pyai/wiki/Initialisers#ones)
* [Constant](https://github.com/benjaminrall/pyai/wiki/Initialisers#constant)
* [RandomUniform](https://github.com/benjaminrall/pyai/wiki/Initialisers#randomuniform)
* [RandomNormal](https://github.com/benjaminrall/pyai/wiki/Initialisers#randomnormal)
* [GlorotUniform](https://github.com/benjaminrall/pyai/wiki/Initialisers#glorotuniform)
* [GlorotNormal](https://github.com/benjaminrall/pyai/wiki/Initialisers#glorotnormal)
* [HeUniform](https://github.com/benjaminrall/pyai/wiki/Initialisers#heuniform)
* [HeNormal](https://github.com/benjaminrall/pyai/wiki/Initialisers#henormal)
## [Regularisers](https://github.com/benjaminrall/pyai/wiki/Regularisers)
* [L1](https://github.com/benjaminrall/pyai/wiki/Regularisers#l1)
* [L2](https://github.com/benjaminrall/pyai/wiki/Regularisers#l2)
* [L1L2](https://github.com/benjaminrall/pyai/wiki/Regularisers#l1l2)
## [Activations](https://github.com/benjaminrall/pyai/wiki/Activations)
* [Linear](https://github.com/benjaminrall/pyai/wiki/Activations#linear)
* [Sigmoid](https://github.com/benjaminrall/pyai/wiki/Activations#sigmoid)
* [Tanh](https://github.com/benjaminrall/pyai/wiki/Activations#tanh)
* [ReLU](https://github.com/benjaminrall/pyai/wiki/Activations#relu)
* [Softmax](https://github.com/benjaminrall/pyai/wiki/Activations#softmax)
## [Losses](https://github.com/benjaminrall/pyai/wiki/Losses)
* [MeanSquaredError](https://github.com/benjaminrall/pyai/wiki/Losses#meansquarederror)
* [BinaryCrossentropy](https://github.com/benjaminrall/pyai/wiki/Losses#binarycrossentropy)
* [CategoricalCrossentropy](https://github.com/benjaminrall/pyai/wiki/Losses#categoricalcrossentropy)
## [Optimisers](https://github.com/benjaminrall/pyai/wiki/Optimisers)
* [SGD](https://github.com/benjaminrall/pyai/wiki/Optimisers#sgd)
* [RMSprop](https://github.com/benjaminrall/pyai/wiki/Optimisers#rmsprop)
* [Adadelta](https://github.com/benjaminrall/pyai/wiki/Optimisers#adadelta)
* [Adagrad](https://github.com/benjaminrall/pyai/wiki/Optimisers#adagrad)
* [Adamax](https://github.com/benjaminrall/pyai/wiki/Optimisers#adamax)
* [Adam](https://github.com/benjaminrall/pyai/wiki/Optimisers#adam)
* [AdamW](https://github.com/benjaminrall/pyai/wiki/Optimisers#adamw)
* [Nadam](https://github.com/benjaminrall/pyai/wiki/Optimisers#nadam)
## [Backend](https://github.com/benjaminrall/pyai/wiki/NN-Backend)
* [Activations](https://github.com/benjaminrall/pyai/wiki/NN-Backend#activations)
* [Losses](https://github.com/benjaminrall/pyai/wiki/NN-Backend#losses)
* [Regularisers](https://github.com/benjaminrall/pyai/wiki/NN-Backend#regularisers)