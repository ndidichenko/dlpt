import math

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import random

plt.style.use('ggplot')
plt.rcParams['figure.figsize'] = (10, 5)
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 16
block_plot = True

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.random.manual_seed(seed)
torch.manual_seed(seed)
torch.backends.deterministic = True
torch.backends.benchmark = True


def create_linear_data(num_data=100, y_offset=0, slope=1.0, stddev=0.3):
    X = 10 * torch.rand(size=[num_data])
    Y = y_offset + slope * X + torch.normal(std=stddev, mean=0, size=[num_data])

    X = X.view((len(X), 1))
    y = Y.view((len(Y), 1))

    return X, Y


def plot_data(x, y, xlim=(0, 10), ylim=(0, 10)):
    plt.figure()
    plt.plot(x, y, "b.")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.show(block=block_plot)


def compute_theta(X, y):
    m = X.shape[0]

    X = torch.cat((torch.ones((m, 1)), X), axis=1)
    y = y.view((m, 1))

    X_T = X.T
    XT_X = torch.matmul(X_T, X)
    XT_X_inv = torch.inverse(XT_X)
    XT_y = torch.matmul(X_T, y)
    theta = torch.matmul(XT_X_inv, XT_y)

    return theta


def predict_y(X, theta):
    X = torch.cat((torch.ones((X.shape[0], 1)), X), axis=1)
    pred_y = torch.matmul(X, theta)

    return pred_y


def create_nonlinear_data(xmin=-10, xmax=10, num_data=100, theta_0 = 0, theta_1=.3, theta_2=.05, noise=.1):
    X = np.linspace(xmin, xmax, num=num_data)
    y = theta_0 + theta_1 * X * np.cos(X) + theta_2 * X ** 2 + noise*np.random.normal(size=num_data)

    X = torch.from_numpy(X)
    y = torch.from_numpy(y)
    X = X.view((len(X), 1))
    y = y.view((len(y), 1))

    return X, y


X, y = create_nonlinear_data(theta_0=-3, noise=.3)

Xf = torch.cat((X*torch.cos(X), X*X), axis=1).float()
temp = Xf.numpy()

# plot_data(X, y, (-10, 10), (-10, 10))

model = nn.Linear(in_features=2, out_features=1)

optimizer = optim.Adam(model.parameters())
criterion = nn.MSELoss()

loss_curve=[]
for epoch in range(10000):
    optimizer.zero_grad()
    output = model(Xf)
    loss = criterion(output, y.float())
    loss.backward()
    optimizer.step()
    loss_curve.append(loss.detach().numpy().item())


loss_values = loss_curve
epochs = range(1, len(loss_values) + 1)
# plt.figure(figsize = [15, 5])
# plt.plot(epochs, loss_values, "orange", label="Training loss")
# plt.title("Training and validation loss")
# plt.xlabel("Epochs")
# plt.ylabel("Loss")
# plt.legend()
# plt.show()

pred_theta_0 = model.state_dict()['bias'][0]
temp = model.state_dict()['weight'][0]
pred_theta_1 = temp[0]
pred_theta_2 = temp[1]

print('Actual Coefficients:\n')
print('theta_0 = ', -3)
print('theta_1 = ', .3)
print('theta_2 = ', .05)
print('\n')
print('Predicted Coefficients:\n')
print('theta_0 = ', pred_theta_0)
print('theta_1 = ', pred_theta_1)
print('theta_2 = ', pred_theta_2)

pred_y = model(Xf).detach().numpy()

plt.plot(X, y, 'b.')
plt.plot(X, pred_y, 'c-')
plt.text(-7, 7.0, 'theta_0 = ' + str(pred_theta_0),    fontsize=14)
plt.text(-7, 6.0, 'theta_1 = ' + str(pred_theta_1), fontsize=14)
plt.text(-7, 5.0, 'theta_2 = ' + str(pred_theta_2), fontsize=14)

plt.xlim(-10, 10)
plt.ylim(-10, 10)
plt.show()
