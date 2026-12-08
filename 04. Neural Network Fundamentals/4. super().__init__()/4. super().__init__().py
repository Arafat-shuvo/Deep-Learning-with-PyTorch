"""
04. super().__init__()

Concept:
    super().__init__() calls the __init__ of the parent class (nn.Module).
    nn.Module.__init__ sets up the internal dictionaries that store parameters
    and sub-modules. If you skip it, PyTorch cannot register your layers.
    Always call it FIRST in your model's __init__.
"""
import torch.nn as nn


# ---------- Plain Python: why super() exists ----------
class Animal:
    def __init__(self, name):
        self.name = name
        print('Animal.__init__ for', name)


class Dog(Animal):
    def __init__(self, name, breed):
        super().__init__(name)                  # run the parent's setup
        self.breed = breed


d = Dog('Rex', 'Labrador')
print('name =', d.name, '| breed =', d.breed)


# ---------- Correct nn.Module ----------
class GoodNet(nn.Module):
    def __init__(self):
        super().__init__()                      # first line
        self.fc = nn.Linear(2, 1)

    def forward(self, x):
        return self.fc(x)


good = GoodNet()
print('\nGoodNet parameters:', [n for n, _ in good.named_parameters()])


# ---------- Forgetting super().__init__() ----------
class BadNet(nn.Module):
    def __init__(self):
        self.fc = nn.Linear(2, 1)               # no super().__init__() call

    def forward(self, x):
        return self.fc(x)


try:
    BadNet()
except AttributeError as err:
    print('\nBadNet error:', err)


# ---------- Old and new syntax are equivalent ----------
class OldStyle(nn.Module):
    def __init__(self):
        super(OldStyle, self).__init__()        # Python 2 style, still works
        self.fc = nn.Linear(2, 1)


class NewStyle(nn.Module):
    def __init__(self):
        super().__init__()                      # recommended in Python 3
        self.fc = nn.Linear(2, 1)


print('\nboth styles work:', len(list(OldStyle().parameters())), len(list(NewStyle().parameters())))

# ---------- Method resolution order ----------
print('\nMRO of GoodNet:', [c.__name__ for c in GoodNet.__mro__])
