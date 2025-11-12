import numpy as np
import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt

plt.style.use('ggplot')
plt.rcParams['figure.figsize'] = (12, 6)


def plot_activation(x, out_x, y_label, title):
    plt.figure()
    plt.plot(x, y, color='b')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(title)
    plt.show()



def sigmoid(z):
    y = 1 / (1 + torch.exp(-z))
    return y


def relu(x):
    return x.clamp(min=0.0)


def tanh(x):
    ex = torch.exp(x)
    e_x = torch.exp(-x)
    return (ex - e_x) / (ex + e_x)


def elu(alpha, x):
    y = torch.where(x >= 0, x, alpha * (torch.exp(x) - 1))
    return y


def softmax(x):
    return torch.exp(x) / torch.sum(torch.exp(x))


x = torch.linspace(-10, 10, 1000)
y = softmax(x)
print(y[:10])

plot_activation(x, y, 'sigmoid(x)', 'Sigmoid Activation')
