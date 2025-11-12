import os
import requests
from zipfile import ZipFile, BadZipFile
import numpy as np
import random

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import unzip


def system_config(SEED_VALUE=42, package_list=None):
    """
    Configures the system environment for PyTorch-based operations.

    Args:
        SEED_VALUE (int): Seed value for random number generation. Default is 42.
        package_list (str): String containing a list of additional packages to install
        for Google Colab or Kaggle. Default is None.

    Returns:
        tuple: A tuple containing the device name as a string and a boolean indicating GPU availability.
    """

    random.seed(SEED_VALUE)
    np.random.seed(SEED_VALUE)
    torch.manual_seed(SEED_VALUE)

    def is_running_in_colab():
        return 'COLAB_GPU' in os.environ

    def is_running_in_kaggle():
        return 'KAGGLE_KERNEL_RUN_TYPE' in os.environ

    #---------------------------------
    # Check for availability of GPUs.
    #---------------------------------
    if torch.cuda.is_available():
        print('Using CUDA GPU')

        # This section for installing packages required by Colab.
        if is_running_in_colab() or is_running_in_kaggle():
            print('Installing required packages...')

        # Set the device to the first CUDA device.
        DEVICE = torch.device('cuda')
        print("Device: ", DEVICE)
        GPU_AVAILABLE = True

        torch.cuda.manual_seed(SEED_VALUE)
        torch.cuda.manual_seed_all(SEED_VALUE)

        # Performance and deterministic behavior.
        torch.backends.cudnn.enabled = True       # Provides highly optimized primitives for DL operations.
        torch.backends.cudnn.deterministic = True # Insures deterministic even when above cudnn is enabled.
        torch.backends.cudnn.benchmark = False    # Setting to True can cause non-deterministic behavior.

    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        print('Using Apple Silicon GPU')

        # Set the device to the Apple Silicon GPU Metal Performance Shader (MPS).
        DEVICE = torch.device("mps")
        print("Device: ", DEVICE)
        # Environment variable that allows PyTorch to fall back to CPU execution
        # when encountering operations that are not currently supported by MPS.
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
        GPU_AVAILABLE = True

        torch.mps.manual_seed(SEED_VALUE)
        torch.use_deterministic_algorithms(True)

    else:
        print('Using CPU')
        DEVICE = torch.device('cpu')
        print("Device: ", DEVICE)
        GPU_AVAILABLE = False

        if is_running_in_colab() or is_running_in_kaggle():
            print('Installing required packages...')
            print('Note: Change runtime type to GPU for better performance.')

        torch.use_deterministic_algorithms(True)

    return str(DEVICE), GPU_AVAILABLE


DEVICE, GPU_AVAILABLE = system_config()



def download_file(url, save_name):
    response = requests.get(url, stream=True)
    with open(save_name, 'wb') as file:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                file.write(chunk)
    print(f"Downloaded: {save_name}")


def download_file(url, save_name):
    response = requests.get(url, stream=True)
    with open(save_name, 'wb') as file:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                file.write(chunk)
    print(f"Downloaded: {save_name}")


URL = r"https://www.dropbox.com/scl/fi/5he9lu6j4jvnpnct4rxnf/dataset_caltech_101_subset.zip?rlkey=a69xlsrzvd4m1u3okutt6h4h8&dl=1"

archive_name = "dataset_caltech_101_subset"

zip_name = f"./{archive_name}.zip"

if not os.path.exists(archive_name):

    download_file(URL, zip_name)
    unzip(zip_name)


class Net(nn.Module):
    def __init__(self,n_classes):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.conv3 = nn.Conv2d(64, 32, 3, 1)
        self.conv4 = nn.Conv2d(32, 32, 3, 1)
        self.fc1 = nn.Linear(10368, 2048)
        self.fc2 = nn.Linear(2048,128)
        self.fc3 = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.conv3(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv4(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.fc3(x)
        return x



from torchvision import datasets, transforms

preprocess = transforms.Compose([transforms.Resize((196,196)),transforms.CenterCrop((160,160)),
                                 transforms.ToTensor()])

# data_root = f"caltech_subset"
data_root = archive_name

train_data_path = os.path.join(data_root, 'train')
test_data_path = os.path.join(data_root, 'test')


train_loader = torch.utils.data.DataLoader(
    datasets.ImageFolder(root=train_data_path, transform=preprocess),
    batch_size=16,
    shuffle=True,
    num_workers=2)



test_loader = torch.utils.data.DataLoader(
    datasets.ImageFolder(root=test_data_path, transform=preprocess),
    batch_size=16,
    shuffle=False,
    num_workers=2
)


from sklearn.metrics import accuracy_score


class CheckInitLossAndAccuracy():
    def __init__(self, net, x, num_classes, target = None):
        self.net = net
        self.x = x
        self.num_classes = num_classes
        self.criterion = nn.CrossEntropyLoss()
        self.batch_size = self.x.size()[0]
        if target is None:
            self.target = torch.randint(0, self.num_classes, size=(self.batch_size,))
        else:
            self.target = target
        self.logits = self.net(self.x)

    def verify_init_loss(self):
        loss = self.criterion(self.logits, self.target)
        print("Expected loss is ", np.log(self.num_classes))
        print("Inferred loss is ", loss.item())
        return None

    def verify_init_accuracy(self):
        predictions = torch.argmax(F.softmax(self.logits, dim=1), axis=1)
        accuracy = accuracy_score(self.target, predictions.detach())
        print("Expected accuracy is ", 1 / self.num_classes)
        print("Inferred accuracy is ", accuracy)
        return None


n = 4
x, target = next(iter(train_loader))

print("num classes are ", n)
model = Net(n)
check = CheckInitLossAndAccuracy(model, x, n, target)
check.verify_init_loss()
check.verify_init_accuracy()


import torch.optim as optim

num_classes = 4
model1 = Net(num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model1.parameters(), lr=0.001, momentum = 0.9)


loss_list = []
num_epochs = 10
for epoch in range(num_epochs):
    per_epoch_loss= 0
    for i, data in enumerate(train_loader):
        optimizer.zero_grad()
        x, target = data
        logits = model1(x)
        loss = criterion(logits, target)
        temp_loss = loss.item()
        per_epoch_loss+=temp_loss
        loss.backward()
        optimizer.step()

    per_epoch_avg_loss = per_epoch_loss/(i+1)
    loss_list.append(per_epoch_avg_loss)
    print("Loss at epoch {0} = {1}".format(epoch+1, per_epoch_avg_loss ))



import torch.optim as optim

num_classes = 4
model2 = Net(num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model2.parameters(), lr=0.001)

x, target = next(iter(train_loader))


loss_list = []
num_iters = 25
for i in range(num_iters):
    optimizer.zero_grad()
    logits = model2(x)
    loss = criterion(logits, target)
    temp_loss = loss.item()
    loss.backward()
    optimizer.step()
    loss_list.append(temp_loss)
    print("Loss at iteration-{} is {}".format(i+1,temp_loss))


criterion = nn.CrossEntropyLoss()

x = torch.zeros(size = (16,3,160,160))
target = torch.randint(0,4,size = (16,))
logits = model1(x)

loss = criterion(logits,target)
print("Loss with zero-valued input is ", loss.item())


import torch.optim as optim

num_classes = 4
model3 = Net(num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model3.parameters(), lr=0.001, momentum=0.9)


loss_list = []
num_epochs = 10
for epoch in range(num_epochs):
    per_epoch_loss= 0
    for i, data in enumerate(train_loader):
        optimizer.zero_grad()
        x, target = data
        model3.train()
        logits = model3(x)
        loss = criterion(logits, target)
        temp_loss = loss.item()
        per_epoch_loss+=temp_loss
        loss.backward()
        optimizer.step()
    per_epoch_avg_loss = per_epoch_loss/(i+1)
    loss_list.append(per_epoch_avg_loss)
    print("Traning loss at epoch {} = {}".format(epoch+1, per_epoch_avg_loss ))

    if(epoch+1)%2==0:
        total_test_loss = 0
        with torch.no_grad():
            model3.eval()
            for j, test_data in enumerate(test_loader):
                test_x, test_target = test_data
                test_logits = model3(test_x)
                test_loss = criterion(test_logits, test_target)
                total_test_loss+= test_loss.item()
            print("Test loss at epoch {} = {}".format(epoch+1, total_test_loss/(j+1)))



class CheckDimsViaBackprop():
    def __init__(self, net_class, x, num_classes, target=None, selected_sample_index=11):
        self.first_model = None
        self.net_class = net_class
        self.x = x
        self.num_classes = num_classes
        self.batch_size = self.x.size()[0]
        self.selected_sample_index = selected_sample_index
        if target is None:
            self.target = torch.randint(0, self.num_classes, size=(self.batch_size,))
        else:
            self.target = target

    def get_batched_gradients_metric(self):
        first_model = self.net_class(self.num_classes)
        self.first_model = first_model
        criterion = nn.CrossEntropyLoss(reduction='none')

        logits = first_model(self.x)
        loss = criterion(logits, self.target)

        mask = torch.zeros_like(loss)
        mask[self.selected_sample_index] = 1
        loss *= mask
        loss = loss.sum()
        loss.backward()
        grad_metric = abs(sum([p.grad.numpy().sum() for p in list(first_model.parameters())]))
        print("Batched Gradient metric =  ", grad_metric)
        return None

    def get_individual_gradients_metric(self):
        second_model = self.net_class(self.num_classes)
        second_model.load_state_dict(self.first_model.state_dict())

        criterion = nn.CrossEntropyLoss(reduction='none')
        logits = second_model(self.x)
        loss = criterion(logits, self.target)

        mask = torch.zeros_like(loss)
        mask[self.selected_sample_index] = 1
        loss *= mask
        temp_loss = loss.clone()

        for i in range(len(temp_loss)):
            second_model.zero_grad()
            temp_img = self.x[i, ...]
            op = second_model(torch.unsqueeze(temp_img, 0))
            temp_target = torch.Tensor([self.target[i]]).long()
            loss = criterion(op, temp_target)
            loss = temp_loss[i]
            loss.backward(retain_graph=True)
            grads = [p.grad.numpy().sum() for p in list(second_model.parameters())]
            grad_metric = abs(sum(grads))
            if grad_metric > 0:
                print("Gradient metric at sample {} =  ".format(i), grad_metric)
        return None


num_classes  = 4

x, target = next(iter(train_loader))


selected_sample_index = 11
check2 = CheckDimsViaBackprop(Net, x, num_classes, target, selected_sample_index)# NOTE - this will expect
# the nn.Module class,
# not the nn.Module object..!!
assert selected_sample_index < x.size()[0]

check2.get_batched_gradients_metric()
check2.get_individual_gradients_metric()