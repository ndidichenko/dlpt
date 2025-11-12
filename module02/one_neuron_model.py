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

y_int = 3
slope = .4
X, y = create_linear_data(y_offset=y_int, slope=slope)

# plot_data(X, y)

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


theta = compute_theta(X, y)
y_int = theta[0].numpy()
slope = theta[1].numpy()

print(slope[0], y_int[0])

def predict_y(X, theta):
    X = torch.cat((torch.ones((X.shape[0], 1)), X), axis=1)
    pred_y = torch.matmul(X, theta)

    return pred_y

pred_y = predict_y(X, theta)
# plt.plot(X, y, "b.")
# plt.plot(X, pred_y, "c-")
# plt.xlim((0, 10))
# plt.ylim((0, 10))
# plt.text(1, 7.0, "theta[0]: Slope = " + str(slope[0]), fontsize=14)
# plt.text(1, 6.5, "theta[1]: Y-Int = " + str(y_int[0]), fontsize=14)
# plt.xlabel("X")
# plt.ylabel("y")
# plt.show()

model = nn.Linear(in_features=1, out_features=1, bias=True)

optimizer = optim.Adam(model.parameters())
criterion = torch.nn.MSELoss()

loss_curve = []
for epoch in range(10000):
    optimizer.zero_grad()
    output = model(X.float())
    loss = criterion(output[:, 0], y.float())
    loss.backward()
    optimizer.step()
    loss_curve.append(loss.detach().numpy().item())

loss_values = loss_curve
epochs = range(1, len(loss_values) + 1)

# plt.figure(figsize=(15,5))
# plt.plot(epochs, loss_values, "orange", label="Training loss")
# plt.title("Training and validation loss")
# plt.xlabel("Epochs")
# plt.ylabel("Loss")
# plt.legend()
# plt.show()

slope = model.state_dict()["weight"][0]
y_int = model.state_dict()["bias"][0]
print(slope[0], y_int)
pred_y = model(X.float()).detach().numpy()
plt.plot(X, y, 'b.')
plt.plot(X, pred_y, 'c-')
plt.text(1, 7.0, 'Slope = ' + str(slope[0].numpy()), fontsize = 14)
plt.text(1, 6.5, 'Y-Int = ' + str(y_int.numpy()),    fontsize = 14)
plt.xlim(0, 10)
plt.ylim(0, 10)
plt.show()