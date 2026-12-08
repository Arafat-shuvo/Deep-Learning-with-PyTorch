"""
01. Class and Object

Concept:
    A class is a blueprint. An object is one instance created from that blueprint.
    - attributes: data stored in the object (self.weight)
    - methods   : functions that belong to the class (forward)
    - __init__  : runs when the object is created
    - __call__  : lets you call the object like a function, neuron(x)
    - inheritance: a child class reuses and changes a parent class
    Every PyTorch layer and model is an object of a class that inherits from nn.Module.
"""
import torch.nn as nn


class Neuron:
    """A tiny neuron to show class, object, attributes and methods."""

    species = 'artificial'                  # class attribute, shared by all objects

    def __init__(self, weight, bias):
        self.weight = weight                # instance attributes
        self.bias = bias

    def forward(self, x):
        return self.weight * x + self.bias

    def __call__(self, x):                  # makes neuron(x) work
        return self.forward(x)

    def __repr__(self):
        return f'Neuron(weight={self.weight}, bias={self.bias})'


# ---------- Creating objects ----------
n1 = Neuron(weight=2.0, bias=1.0)
n2 = Neuron(weight=-1.0, bias=0.5)
print(n1)
print(n2)
print('n1(3) =', n1(3))                    # 2*3 + 1 = 7
print('n2(3) =', n2(3))                    # -1*3 + 0.5 = -2.5
print('shared class attribute:', n1.species, n2.species)

# Objects are independent
n1.weight = 10.0
print('after changing n1.weight -> n1(3) =', n1(3), '| n2(3) =', n2(3))


# ---------- Inheritance ----------
class ReLUNeuron(Neuron):
    def forward(self, x):
        out = super().forward(x)            # reuse the parent's code
        return max(0.0, out)                # then add ReLU


r = ReLUNeuron(weight=1.0, bias=-5.0)
print('\nReLUNeuron(2) =', r(2.0), '(negative result becomes 0)')
print('ReLUNeuron(9) =', r(9.0))
print('isinstance(r, Neuron):', isinstance(r, Neuron))

# ---------- Connection to PyTorch ----------
layer = nn.Linear(2, 1)                     # an object of the class nn.Linear
print('\ntype(layer):', type(layer))
print('is an nn.Module:', isinstance(layer, nn.Module))
print('callable like our Neuron:', callable(layer))
