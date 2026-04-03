import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_mnist_loaders(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.view(-1)),
    ])

    train_dataset = torchvision.datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = torchvision.datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

    return train_dataset, test_dataset, train_loader, test_loader


class SimpleANN(nn.Module):
    def __init__(self, input_size=784, hidden_size=256, num_classes=10):
        super(SimpleANN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out


def train_ann(model, train_loader, test_loader, device, num_epochs=3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_acc_history = []
    test_acc_history = []

    for epoch in range(num_epochs):
        start_time = time.time()

        model.train()
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_acc = 100 * correct_train / total_train
        train_acc_history.append(train_acc)

        model.eval()
        correct_test = 0
        total_test = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)

                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()

        test_acc = 100 * correct_test / total_test
        test_acc_history.append(test_acc)

        end_time = time.time()
        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Train Acc: {train_acc:.2f}%, "
            f"Test Acc: {test_acc:.2f}%, "
            f"Time: {end_time - start_time:.2f}s"
        )

    return train_acc_history, test_acc_history


class SurrogateHeaviside(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor, alpha):
        spike = (input_tensor >= 0).float()
        ctx.save_for_backward(input_tensor)
        ctx.alpha = alpha
        return spike

    @staticmethod
    def backward(ctx, grad_output):
        input_tensor, = ctx.saved_tensors
        alpha = ctx.alpha
        grad_input = grad_output.clone()
        surrogate_grad = (alpha / 2) / (1 + (alpha * torch.pi * input_tensor / 2).pow(2))
        grad_input = grad_input * surrogate_grad
        return grad_input, None


def surrogate_heaviside(x, alpha=2.0):
    return SurrogateHeaviside.apply(x, alpha)


class LIFNode(nn.Module):
    def __init__(self, tau_m=2.0, v_th=1.0, alpha=2.0):
        super(LIFNode, self).__init__()
        self.decay = 1.0 - (1.0 / tau_m)
        self.v_th = v_th
        self.alpha = alpha

    def forward(self, x, v_mem):
        v_mem_new = v_mem * self.decay + x
        input_tensor = v_mem_new - self.v_th
        spike = surrogate_heaviside(input_tensor, self.alpha)
        v_mem_next = v_mem_new - self.v_th
        return spike, v_mem_next


class SimpleSNN(nn.Module):
    def __init__(self, input_size=784, hidden_size=256, num_classes=10, T=20):
        super(SimpleSNN, self).__init__()
        self.T = T

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.lif = LIFNode(tau_m=2.0, v_th=1.0, alpha=2.0)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        batch_size = x.size(0)
        device = x.device

        v_mem_hidden = torch.zeros(batch_size, self.fc1.out_features, device=device)
        v_mem_output = torch.zeros(batch_size, self.fc2.out_features, device=device)

        current_hidden = self.fc1(x)
        out_spikes_record = []

        for t in range(self.T):
            spike, v_mem_hidden = self.lif(current_hidden, v_mem_hidden)
            out_spikes_record.append(spike)
            current = self.fc2(spike)
            v_mem_output = 0.5 * v_mem_output + current

        out = v_mem_output
        out_spikes_tensor = torch.stack(out_spikes_record, dim=1)
        return out, out_spikes_tensor


def train_snn(model, train_loader, test_loader, device, num_epochs=3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_acc_history = []
    test_acc_history = []

    for epoch in range(num_epochs):
        start_time = time.time()

        model.train()
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs, _ = model(images)
            loss = criterion(outputs, labels)

            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_acc = 100 * correct_train / total_train
        train_acc_history.append(train_acc)

        model.eval()
        correct_test = 0
        total_test = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs, _ = model(images)

                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()

        test_acc = 100 * correct_test / total_test
        test_acc_history.append(test_acc)

        end_time = time.time()
        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Train Acc: {train_acc:.2f}%, "
            f"Test Acc: {test_acc:.2f}%, "
            f"Time: {end_time - start_time:.2f}s"
        )

    return train_acc_history, test_acc_history


def plot_surrogate_gradient(alpha_param=2.0):
    x = torch.linspace(-3, 3, 500, requires_grad=True)
    y_heaviside = surrogate_heaviside(x, alpha=alpha_param)
    dummy_loss = y_heaviside.sum()
    dummy_loss.backward()
    y_grad = x.grad

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(x.detach().numpy(), y_heaviside.detach().numpy(), label="Forward: Heaviside Step", color="blue")
    plt.title("Forward Pass: 离散脉冲的产生")
    plt.xlabel("膜电位差 (V - V_th)")
    plt.ylabel("Output Spike (0 或 1)")
    plt.grid(True, linestyle="--")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(
        x.detach().numpy(),
        y_grad.detach().numpy(),
        label=f"Backward: ATan Derivative (alpha={alpha_param})",
        color="red",
    )
    plt.title("Backward Pass: 替代阶跃函数的“欺骗”导数")
    plt.xlabel("膜电位差 (V - V_th)")
    plt.ylabel("Gradient")
    plt.grid(True, linestyle="--")
    plt.legend()

    plt.tight_layout()
    plt.show()
