# Numpy AI Wiki

Numpy AI is a complete artificial intelligence library built from scratch using pure Python and Numpy. It aims to provide clear reference implementations of many algorithms for educational purposes.

This wiki contains comprehensive documentation, API references, and usage examples for all elements of the Numpy AI library.

```py
import numpyai as npai
```

## Library Modules

### [Neural Networks](nn)

```py
npai.nn
```
Tools to build and train deep neural network models. Includes a wide range of layers, optimisers, and losses to give massive control over your networks. Also includes built-in loaders for a set of sample datasets such as MNIST and CIFAR.

### [Supervised Learning](supervised)
```py
npai.supervised
```
Classical supervised machine learning algorithms for classification and regression.

### [Preprocessing](preprocessing)
```py
npai.preprocessing
```
Tools for preparing and cleaning data for training.

### [Feature Extraction](feature_extraction)
```py
npai.feature_extraction
```
Methods for transforming raw data into numerical features. Includes methods such as TF-IDF and Count vectorisers for text, and HOG (Histogram of Oriented Gradients) for computer vision. 

### [Backend](backend)
```py
npai.backend
```
Core infrastructure shared between other modules.

## Quick Links

* [GitHub Repository](https://github.com/benjaminrall/numpy-ai-kit)
* [Installation Guide](https://github.com/benjaminrall/numpy-ai-kit#installation)
* [PyPI Page](https://pypi.org/project/numpy-ai-kit/)

*Numpy AI Wiki v0.1.3*