import numpy as np
import torch
import matplotlib.pyplot as plt

plt.style.use('ggplot')

plt.rcParams['figure.figsize'] = (15, 6)
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14

def create_data(num_data=30):
    torch.manual_seed(42)
    x1 = 10 * torch.rand(num_data)
    y1 = x1 + torch.randn(num_data) * 0.3

    return x1, y1


def plot_linear_model(x, y, m_best, xlim=(0, 10), ylim=(0, 10)):
    xmin = torch.min(x)
    xmax = torch.max(x)
    ymin = torch.min(y)
    ymax = torch.max(y)

    xplot = np.linspace(xmin, xmax, 2)
    yplot = m_best * xplot

    plt.figure()
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.plot(xplot, yplot, "c-")
    plt.scatter(x, y, color='blue', s=20)
    plt.xlabel('x')
    plt.ylabel('y')
    xc = 0.05 * (xmax - xmin)
    yc = 0.95 * (ymax - ymin)
    plt.text(xc, yc, 'Slope: ' + str(int(m_best * 1000) / 1000), fontsize=14)
    plt.show()


x, y = create_data()

xmin = torch.min(x)
xmax = torch.max(x)

xplot = torch.linspace(xmin, xmax, 2)
m0 = 2
yplot = m0 * xplot

# plt.figure()
# plt.scatter(x, y, color='blue', s=20)
# plt.xlabel('x')
# plt.ylabel('y')
# plt.plot(xplot, yplot, 'c--')
# plt.title('Sample Data with Initial Line')
# plt.text(1, 7, 'Initial Slope of Line: ' + str(m0), fontsize=14)
# plt.xlim(0, 10)
# plt.ylim(0, 10)
# plt.show()

min_val, max_val = 0.0, 2.0

num_steps = 50

step_size = (min_val + max_val) / (num_steps - 1)

m = torch.zeros(num_steps)
loss = torch.zeros(num_steps)

for i in range(num_steps):
    m[i] = min_val + step_size * i
    e = y - m[i] * x
    loss[i] = torch.sum(torch.mul(e, e)) / len(x)

i = torch.argmin(loss)

m_best = m[i].numpy()

print(f'Minimum loss: {loss[i]}')
print(f'Best parameter: {m_best}')

# plt.figure
# plt.plot(m.numpy(), loss.numpy(), 'c-')
# plt.xlabel('m')
# plt.ylabel('Loss')
# plt.title("Brute Force Search")
# plt.show()
#
# plot_linear_model(x, y, m_best)

num_iter0 = 50
lr0 = 0.005

m0 = 2

max_loss = 30.0
num_iter = num_iter0
lr = lr0
m = m0

loss_gd = torch.zeros(num_iter)
slopes = torch.zeros(num_iter)

for i in range(num_iter):
    e = y - m * x
    loss_gd[i] = torch.sum(torch.mul(e, e)) / len(x)

    g = -2.0 * torch.sum(x * e) / len(x)

    m -= lr * g
    slopes[i] = m

loss_best, index = torch.min(loss_gd, 0)
m_best = slopes[index].numpy()

print("Best iteration: ", index.numpy())
print("Minimum loss:   ", loss_best.numpy())
print("Best parameter: ", m_best)

# Plot loss vs m
# plt.figure
# plt.plot(loss_gd.numpy(), "c-")
# plt.xlim(0, num_iter)
# plt.ylim(0, max_loss)
# plt.ylabel("Loss")
# plt.xlabel("Iterations")
# plt.title("Gradient Descent")
# plt.show()
#
# plot_linear_model(x, y, m_best)

num_iter = num_iter0
lr = lr0
m = m0

loss_sgd = torch.zeros(num_iter)

for i in range(0, num_iter):
    k = torch.randint(0, len(y), (1,))[0]

    e = y - m * x
    loss_sgd[i] = torch.sum(e * e) / len(x)

    g = -2.0 * x[k] * (y[k] - m * x[k])
    m -= lr * g

m_final = m.numpy()
print("Final loss:      ", loss_sgd[-1].numpy())
print("Final parameter: ", m_final)

# Plot loss vs m
# plt.figure
# plt.plot(loss_sgd.numpy(), 'c-')
# plt.xlim(0, num_iter)
# plt.ylim(0, max_loss)
# plt.ylabel('Loss')
# plt.xlabel('Iterations')
# plt.title('Stochastic Gradient Descent')
# plt.show();
#
# plot_linear_model(x, y, m_final)

num_iter = num_iter0
lr = lr0
m = m0

batch_size = 10

loss_sgd_mb = torch.zeros(num_iter)

for i in range(num_iter):
    k = torch.randint(0, len(y), (batch_size,))

    e = y[k] - m * x[k]
    loss_sgd_mb[i] = torch.sum(e * e) / batch_size

    g = -2.0 / batch_size * torch.sum(x[k] * e)
    m -= lr * g

m_final = m.numpy()
print("Final loss:      ", loss_sgd_mb[-1].numpy())
print("Final parameter: ", m_final)

# Plot loss vs m
# plt.figure
# plt.plot(loss_sgd_mb.numpy(), 'c-')
# plt.xlim(0, num_iter)
# plt.ylim(0, max_loss)
# plt.ylabel('Loss')
# plt.xlabel('Iterations')
# plt.title('Stochastic Gradient Descent with Mini-Batch')
# plt.show();
#
# plot_linear_model(x, y, m_final)

x = torch.tensor(4.0, requires_grad=True)

y = x ** 2

y.backward()
print(f'dy_dx: {x.grad}')

w1 = torch.tensor(5.0, requires_grad=True)
w2 = torch.tensor(3.0, requires_grad=True)

z = 3 * w1 ** 2 + 2 * w1 * w2

z.backward()

print(f"dz_dw1: {w1.grad}")
print(f"dz_dw2: {w2.grad}")

a = torch.rand((3, 5), requires_grad=True)
result = a * 5
print(result)

mean_result = result.sum()

mean_result.backward()

print(f"dz_dw1: \n {a.grad}")

a = torch.randn((3, 5), requires_grad=True)
detached_a = a.detach()

detached_result = a * 5
result = a * 10

mean_result = result.sum()
mean_result.backward()
print(f"a.grad:\n{a.grad}")

# try:
#     mean_detached_result = detached_result.sum()
#     mean_detached_result.backward()
#     print(f"detached_result.grad: {detached_result.grad}")
# except RuntimeError as e:
#     print("\n", e)

x, y = create_data()

num_iter = 100
lr = 0.01

m = torch.nn.Parameter(torch.tensor(m0, dtype=torch.float32))

loss_autograd_gd = torch.zeros(num_iter)

slopes = torch.zeros(num_iter)

for i in range(num_iter):
    loss = ((y - m * x) ** 2).mean()

    loss.backward()

    dl_dm = m.grad

    with torch.no_grad():
        m -= lr * dl_dm
        m.grad = None

    loss_autograd_gd[i] = loss.detach()
    slopes[i] = m.detach()

loss_best, idx = torch.min(loss_autograd_gd, 0)
m_best = slopes[idx].numpy()

print("Best iteration: ", index.numpy())
print("Minimum loss:   ", loss_best.numpy())
print("Best parameter: ", m_best)

# Plot loss vs m
plt.figure
plt.plot(loss_autograd_gd.numpy(), "c-")
plt.xlim(0, num_iter)
plt.ylim(0, max_loss)
plt.ylabel("Loss")
plt.xlabel("Iterations")
plt.title("Gradient Descent")
plt.show()

plot_linear_model(x, y, m_best)