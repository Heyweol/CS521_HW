import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

torch.manual_seed(0)
train_set = torchvision.datasets.MNIST("./data", train=True,download=True, transform=transforms.ToTensor())
test_set = torchvision.datasets.MNIST("./data", train=False,download=True, transform=transforms.ToTensor())
train_loader = torch.utils.data.DataLoader(train_set, batch_size=128,shuffle=True)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000)
HIDDEN_SIZES =[2, 3, 5, 10, 20] 
EPOCHS = 5

def make_model(m):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 512), nn.ReLU(),
        nn.Linear(512, 256), nn.ReLU(),
        nn.Linear(256, m),
        nn.Linear(m, 10),
    )

def train(model):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(EPOCHS):
        for x, y in train_loader:
            loss = nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

def accuracy(model):
    correct = 0
    with torch.no_grad():
        for x, y in test_loader:
            correct+=(model(x).argmax(dim=1) == y).sum().item()
    return correct/len(test_set)

def feature_dimensionality(W):
    W_hat = W/W.norm(dim=1, keepdim=True)
    return W.norm(dim=1) ** 2 / ((W_hat @ W.T) ** 2).sum(dim=1)

accuracies, total_dims, weights = [], [], []
for m in HIDDEN_SIZES:
    model = make_model(m)
    train(model)
    W = model[-1].weight.detach()
    D = feature_dimensionality(W)
    accuracies.append(accuracy(model))
    total_dims.append(D.sum().item())
    weights.append(W)
    print(f"m = {m}: test accuracy {accuracies[-1]:.4f}, sum of D_i{total_dims[-1]:.2f}, "f"D_i per class {[round(d, 2) for d in D.tolist()]}")

fig, axes = plt.subplots(1, len(HIDDEN_SIZES), figsize=(4 *len(HIDDEN_SIZES), 4))
for ax, m, W in zip(axes, HIDDEN_SIZES, weights):
    gram = W @ W.T
    limit = gram.abs().max()
    ax.imshow(gram, cmap="bwr", vmin=-limit, vmax=limit)
    ax.set_title(f"$W W^T$, m = {m}")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
fig.tight_layout()
fig.savefig("superposition_gram.png", dpi=150)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].plot(HIDDEN_SIZES, accuracies, "o-")
axes[0].set_xlabel("neurons m")
axes[0].set_ylabel("test accuracy")
axes[0].set_title("Accuracy")
axes[1].plot(HIDDEN_SIZES, total_dims, "o-", label="sum of $D_i$ (10classes)")
axes[1].plot(HIDDEN_SIZES, HIDDEN_SIZES, "--", label="m")
axes[1].axhline(10, color="gray", linestyle=":", label="10 features")
axes[1].set_xlabel("neurons m")
axes[1].set_ylabel("dimensions")
axes[1].set_title("Dimensions used by the features")
axes[1].legend()
W2 = weights[0]
for c in range(10):
    axes[2].arrow(0, 0, W2[c, 0].item(), W2[c, 1].item(), head_width=0.05,length_includes_head=True)
    axes[2].text(W2[c, 0].item() * 1.1, W2[c, 1].item() * 1.1, str(c))
limit = W2.abs().max().item() * 1.3
axes[2].set_xlim(-limit, limit)
axes[2].set_ylim(-limit, limit)
axes[2].set_aspect("equal")
axes[2].set_title("Class directions for m = 2")
fig.tight_layout()
fig.savefig("superposition_metrics.png", dpi=150)