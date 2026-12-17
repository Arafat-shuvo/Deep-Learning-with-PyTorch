"""
04. super().__init__()

Concept:
    super().__init__() calls the __init__ of the parent class (nn.Module).
    nn.Module.__init__ sets up the internal dictionaries that store parameters
    and sub-modules. If you skip it, PyTorch cannot register your layers.
    Always call it FIRST in your model's __init__.
"""
# বাংলা ব্যাখ্যা:
#   super().__init__() parent class (nn.Module)-এর __init__ চালায়।
#   nn.Module.__init__ ভেতরে parameter ও sub-module জমা রাখার dictionary-গুলো বানায়।
#   এটা বাদ দিলে PyTorch আপনার layer নিবন্ধন করতে পারবে না। সবসময় প্রথম লাইনে ডাকুন।
import torch.nn as nn


# ---------- Plain Python: why super() exists ----------
# বাংলা: সাধারণ Python-এ super() কেন লাগে তার উদাহরণ: Dog, Animal-এর সেটআপ চালিয়ে তারপর নিজেরটা করে
class Animal:
    def __init__(self, name):
        self.name = name
        print('Animal.__init__ for', name)


class Dog(Animal):
    def __init__(self, name, breed):
        super().__init__(name)                  # run the parent's setup
                                                # parent-এর সেটআপ চালানো
        self.breed = breed


d = Dog('Rex', 'Labrador')
print('name =', d.name, '| breed =', d.breed)


# ---------- Correct nn.Module ----------
class GoodNet(nn.Module):
    def __init__(self):
        super().__init__()                      # first line
                                                # প্রথম লাইনেই ডাকা হয়েছে (সঠিক)
        self.fc = nn.Linear(2, 1)

    def forward(self, x):
        return self.fc(x)


good = GoodNet()
print('\nGoodNet parameters:', [n for n, _ in good.named_parameters()])     # layer নিবন্ধিত হয়েছে


# ---------- Forgetting super().__init__() ----------
# বাংলা: super().__init__() ভুলে গেলে layer assign করতে গিয়েই AttributeError আসে
class BadNet(nn.Module):
    def __init__(self):
        self.fc = nn.Linear(2, 1)               # no super().__init__() call
                                                # super ডাকা হয়নি (ভুল)

    def forward(self, x):
        return self.fc(x)


try:
    BadNet()
except AttributeError as err:
    print('\nBadNet error:', err)


# ---------- Old and new syntax are equivalent ----------
# বাংলা: পুরনো (Python 2) ও নতুন সিনট্যাক্স একই কাজ করে, Python 3-এ নতুনটা ব্যবহার করা উচিত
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
# বাংলা: MRO = Python কোন ক্রমে class-গুলোর method খোঁজে তার তালিকা
print('\nMRO of GoodNet:', [c.__name__ for c in GoodNet.__mro__])
