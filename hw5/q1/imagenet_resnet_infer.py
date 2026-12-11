import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import json
import os 

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, spearmanr
from skimage.segmentation import mark_boundaries, slic
from sklearn.linear_model import Ridge

# Load the pre-trained ResNet18 model
model = models.resnet18(pretrained=True)
model.eval()  # Set model to evaluation mode

model.requires_grad_(False)
torch.manual_seed(0)
np.random.seed(0)

crop = transforms.Compose([transforms.Resize(256),
                           transforms.CenterCrop(224)])

normalize = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])])

preprocess = transforms.Compose([crop, normalize])

# Load the ImageNet class index mapping
with open("imagenet_class_index.json") as f:
    class_idx = json.load(f)
idx2label = [class_idx[str(k)][1] for k in range(len(class_idx))]
idx2synset = [class_idx[str(k)][0] for k in range(len(class_idx))]
id2label = {v[0]: v[1] for v in class_idx.values()}

imagenet_path = './imagenet_samples'

NUM_SEGMENTS = 100 
NUM_SAMPLES = 1000
KERNEL_WIDTH = 0.25 

NOISE_LEVEL = 0.15 
NUM_NOISY = 50   
def lime(x, img, label):
    segments = slic(img, n_segments=NUM_SEGMENTS, compactness=10,start_label=0)
    n = segments.max() + 1
    z = np.random.randint(0, 2, size=(NUM_SAMPLES, n))
    z[0]=1
    probs=[]
    with torch.no_grad():
        for i in range(0, NUM_SAMPLES, 50):
            masks = torch.tensor(z[i:i + 50][:, segments],dtype=torch.float32)
            out = model(x * masks.unsqueeze(1))
            probs.append(torch.softmax(out, dim=1)[:, label])
    probs = torch.cat(probs).numpy()
    distances = 1 - np.sqrt(z.sum(axis=1) / n)
    weights = np.exp(-distances**2/KERNEL_WIDTH**2)
    surrogate = Ridge(alpha=1.0)
    surrogate.fit(z, probs, sample_weight=weights)
    return segments, surrogate.coef_

def gradient(x, label, noise_level=0.0, num_samples=1):
    sigma = noise_level * (x.max() - x.min())
    noisy = x.repeat(num_samples, 1, 1, 1) + sigma*torch.randn(num_samples, *x.shape[1:])
    noisy.requires_grad_(True)
    model(noisy)[:, label].sum().backward()
    grad = noisy.grad.mean(dim=0) 
    return grad.abs().sum(dim=0).numpy() 

# List of image file paths
image_paths = os.listdir(imagenet_path)
correlations = []

for img_path in image_paths:
    # Open and preprocess the image
    img_dir = os.path.join(imagenet_path, img_path)
    my_img = os.path.join(img_dir, os.listdir(img_dir)[2])
    input_image = Image.open(my_img).convert('RGB')
    input_tensor = preprocess(input_image)
    input_batch = input_tensor.unsqueeze(0)  # Create a mini-batch as expected by the model

    # Move the input and model to GPU if available
    if torch.cuda.is_available():
        input_batch = input_batch.to('cuda')
        model.to('cuda')

    # Perform inference
    with torch.no_grad():
        output = model(input_batch)

    # Get the predicted class index
    _, predicted_idx = torch.max(output, 1)
    predicted_idx = predicted_idx.item()
    predicted_synset = idx2synset[predicted_idx]
    predicted_label = idx2label[predicted_idx]

    print(f"Predicted label: {predicted_synset} ({predicted_label})")

    img = np.array(crop(input_image))
    segments, lime_weights = lime(input_batch, img, predicted_idx)
    smoothgrad = gradient(input_batch, predicted_idx, NOISE_LEVEL, NUM_NOISY)
    print(f"{img_path}: {segments.max() + 1} superpixels")

    # SmoothGrad on the superpixels: sum of the scores in each superpixel
    smoothgrad_superpixel = np.array([smoothgrad[segments == k].sum() for k in range(segments.max() + 1)])
    tau, _ = kendalltau(np.abs(lime_weights), smoothgrad_superpixel)
    rho, _ = spearmanr(np.abs(lime_weights), smoothgrad_superpixel)
    correlations.append((img_path, tau, rho))

    limit = np.abs(lime_weights).max()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    axes[0].imshow(img)
    axes[0].set_title(f"{img_path}\npredicted: {predicted_label}")
    axes[1].imshow(mark_boundaries(img, segments))
    axes[1].imshow(lime_weights[segments], cmap="bwr", vmin=-limit, vmax=limit, alpha=0.6)
    axes[1].set_title("LIME")
    axes[2].imshow(smoothgrad, cmap="gray", vmax=np.percentile(smoothgrad, 99))
    axes[2].set_title("SmoothGrad")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"explanation_{img_path}.png", dpi=150)

    if img_path == image_paths[0]:
        plain = gradient(input_batch, predicted_idx)
        fig2, axes2 = plt.subplots(1, 3, figsize=(10, 3.6))
        axes2[0].imshow(img)
        axes2[0].set_title(f"predicted: {predicted_label}")
        axes2[1].imshow(plain, cmap="gray", vmax=np.percentile(plain, 99))
        axes2[1].set_title("Plain gradient")
        axes2[2].imshow(smoothgrad, cmap="gray", vmax=np.percentile(smoothgrad, 99))
        axes2[2].set_title("SmoothGrad")
        for ax in axes2:
            ax.axis("off")
        fig2.tight_layout()
        fig2.savefig("gradient_vs_smoothgrad.png", dpi=150)

print("\nimage | Kendall-Tau | Spearman")
for name, tau, rho in correlations:
    print(f"{name} | {tau:.3f} | {rho:.3f}")
