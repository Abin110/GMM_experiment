import random
import time

from attack import evaluation
import torch
import torchvision
from torchvision.transforms import transforms



device = 'cuda'



# Define the transformation for images
transform = transforms.Compose([
        transforms.Resize(256),                      # Resize the image to 256x256
        transforms.CenterCrop(224),                  # Crop the center 224x224 region
        transforms.ToTensor(),                       # Convert PIL Image to PyTorch Tensor
        transforms.Normalize(                        # Normalize the image
        mean=[0.485, 0.456, 0.406],  # Mean of ImageNet dataset
        std=[0.229, 0.224, 0.225]  # Std deviation of ImageNet dataset
    )
    # Std deviation of ImageNet dataset

    ])
# Create the dataset
dataset_path = "F:\ILSVRC2012_img_\ILSVRC2012_img_val"
dataset = torchvision.datasets.ImageFolder(root=dataset_path, transform=transform)

# Randomly choose 1,000 images from the dataset
random.seed(42)  # Set a seed for reproducibility
selected_indices = random.sample(range(len(dataset)), 1000)
subset_dataset = torch.utils.data.Subset(dataset, selected_indices)

# Create the dataloader
batch_size = 4  # You can adjust this as needed
dataloader = torch.utils.data.DataLoader(subset_dataset, batch_size=batch_size, shuffle=True)

# Run the targeted attack

path = ['data/logo/MIT.png', 'data/logo/CMU.png', 'data/logo/Berkely.png']
list = [25, 45, 65]

model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
model.to(device)
model.eval()

start = time.perf_counter()
evaluation(dataloader, model, path[1], batch_size)

end = time.perf_counter()

print('Time consume:', end-start)
