import os
import random
from io import BytesIO
from math import sqrt
import foolbox
import numpy as np
from PIL import Image, ImageFilter
import torchvision.transforms.functional as TF
import torch.nn.functional as F
from skimage.transform import rotate
from skimage.util import view_as_blocks
from torchvision import transforms
from torchvision.utils import save_image
import torchvision.utils as vutils
from rs_process import TamperDetection
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from tqdm import tqdm
import foolbox as fb
import foolbox.attacks as fa




# 设置设备 GPU
device = "cuda"
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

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


class Attacks:

    @staticmethod
    def mgs(model, x, target, mask, eps=0.03, alpha=0.05, iters=40):
        device = x.device
        noise = ((torch.randn_like(x) + 1e-6) * mask).to(device)

        for i in range(iters):
            alpha = alpha - (alpha - alpha / 100) / iters * i

            noise.requires_grad_(True)
            output = model(x + noise)
            loss = F.cross_entropy(output, target)
            loss.backward(retain_graph=True)

            grad, = torch.autograd.grad(loss, [noise])
            noise = noise - grad.detach().sign() * mask * alpha

            noise = torch.minimum(torch.maximum(noise, torch.zeros_like(x) - eps), torch.zeros_like(x) + eps)

            noise.grad = None

        x_adv = x + noise

        return x_adv


def visualize_images(original_images, adv_images, labels, predictions, pos_images, save_path='visualization.png'):
    batch_size = original_images.size(0)

    fig, axes = plt.subplots(batch_size, 2, figsize=(8, batch_size * 4))

    for i in range(batch_size):

        axes[i, 0].imshow(original_images[i].permute(1, 2, 0).cpu().detach().numpy())

        axes[i, 1].imshow(adv_images[i].permute(1, 2, 0).cpu().detach().numpy())


    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def compute_ssim_psnr(img1, img2):
    img1 = img1.permute(0, 2, 3, 1).cpu().detach().numpy()
    img2 = img2.permute(0, 2, 3, 1).cpu().detach().numpy()

    ssim_value = calculate_ssim(img1, img2)
    psnr_value = calculate_psnr(img1, img2)

    return ssim_value, psnr_value


def calculate_ssim(img1, img2, win_size=11, channel_axis=-1):

    img1 = torch.from_numpy(img1)
    img2 = torch.from_numpy(img2)

    img1_mean = img1.mean(dim=(0, 1, 2))
    img2_mean = img2.mean(dim=(0, 1, 2))

    img1_var = ((img1 - img1_mean) ** 2).mean(dim=(0, 1, 2))
    img2_var = ((img2 - img2_mean) ** 2).mean(dim=(0, 1, 2))
    img_covar = ((img1 - img1_mean) * (img2 - img2_mean)).mean(dim=(0, 1, 2))

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    ssim_val = ((2 * img1_mean * img2_mean + c1) * (2 * img_covar + c2)) / \
               ((img1_mean ** 2 + img2_mean ** 2 + c1) * (img1_var + img2_var + c2))

    ssim_val = ssim_val.mean()

    return ssim_val.item()


def calculate_psnr(img1, img2):

    img1 = torch.from_numpy(img1)
    img2 = torch.from_numpy(img2)

    mse = F.mse_loss(img1, img2)

    psnr_val = 20 * torch.log10(255.0 / torch.sqrt(mse))

    return psnr_val.item()


def add_noise(image_tensor, num_pixels=10):
    """
    对图像张量添加随机的噪声像素。

    :param image_tensor: 输入图像（PyTorch张量，形状为 (B, C, H, W)）。
    :param num_pixels: 添加的噪声像素数量。
    :return: 带有噪声的图像（PyTorch张量，形状为 (B, C, H, W)）。
    """
    # 确保图像张量在 [0, 1] 范围内
    if image_tensor.max() > 1:
        image_tensor = image_tensor / 255.0

    b, c, h, w = image_tensor.shape

    for i in range(b):
        for _ in range(num_pixels):
            # 随机生成噪声像素的位置
            y = np.random.randint(0, h)
            x = np.random.randint(0, w)

            # 随机生成噪声
            noise = torch.rand(c)

            # 将噪声应用到图像上
            image_tensor[i, :, y, x] = noise

    return image_tensor


def add_noise(image_tensor, num_patches=10):
    """
    对图像张量添加随机大小的噪声区域。

    :param image_tensor: 输入图像（PyTorch张量，形状为 (B, C, H, W)）。
    :param num_patches: 添加的噪声区域数量。
    :return: 带有噪声的图像（PyTorch张量，形状为 (B, C, H, W)）。
    """
    # 确保图像张量在 [0, 1] 范围内
    if image_tensor.max() > 1:
        image_tensor = image_tensor / 255.0

    b, c, h, w = image_tensor.shape
    l = []

    for i in range(b):
        x = random.randint(0, 1)
        if x == 0:
            for _ in range(num_patches):
                # 随机生成噪声区域的大小和位置
                patch_h = np.random.randint(1, h // 4)
                patch_w = np.random.randint(1, w // 4)
                y = np.random.randint(0, h - patch_h)
                x = np.random.randint(0, w - patch_w)

                # 随机生成噪声
                noise = torch.rand(c, patch_h, patch_w)

                # 将噪声区域应用到图像上
                image_tensor[i, :, y:y + patch_h, x:x + patch_w] = noise
                l.append(x)

    return image_tensor,l



from functools import reduce



def evaluation(dataloader, model, watermark_path, batch_size):

    top1_accuracy_before_attack = 0
    top5_accuracy_before_attack = 0
    top1_accuracy_after_attack = 0
    top5_accuracy_after_attack = 0
    total = 0.0
    total_ssim = 0.0
    total_psnr = 0.0
    total_check_rate = 0

    targeted_label = torch.tensor([0, 0, 0, 0]).to(device)
    temperdetec = TamperDetection(10)
    mask = temperdetec.enmask(watermark_path, 224,  224)

    pbar = tqdm(dataloader)

    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        adv_images = Attacks.mgs(model, images, targeted_label, mask=mask).to(device)
        perturbation = adv_images - images
        outputs = model(images).to(device)
        adv_outputs = model(adv_images).to(device)
        adv_images, lis = add_noise(adv_images)
        perturbation = adv_images - images




        for i in range(4):

            check = temperdetec.demask(perturbation[i])
            check = check[0:-1]

            if False in check:
                total_check_rate += 1




        # 攻击性能评估
        _, predicted = torch.max(outputs, 1)
        _, adv_predicted = torch.max(adv_outputs, 1)
        _, top5_predicted = torch.topk(outputs, 5, dim=1)
        _, adv_top5_predicted = torch.topk(adv_outputs, 5, dim=1)
        total += labels.size(0)
        top1_accuracy_before_attack += (predicted == labels.to(device)).sum().item()
        top5_accuracy_before_attack += torch.sum(torch.eq(top5_predicted, labels.unsqueeze(1).expand_as(top5_predicted))).item()
        top1_accuracy_after_attack += (adv_predicted == labels.to(device)).sum().item()
        top5_accuracy_after_attack += torch.sum(torch.eq(adv_top5_predicted, labels.unsqueeze(1).expand_as(adv_top5_predicted))).item()
        total_ssim += compute_ssim_psnr(adv_images, images)[0]
        total_psnr += compute_ssim_psnr(adv_images, images)[1]






        pbar.set_description('Processing')


    print(f'Top-1 Accuracy before attack: {(100 * (top1_accuracy_before_attack / total)):.4f}%')
    print(f'Top-5 Accuracy before attack: {(100 * (top5_accuracy_before_attack / total)):.4f}%')
    print(f'Top-1 Accuracy after attack: {(100 * (top1_accuracy_after_attack / total)):.4f}%')
    print(f'Top-5 Accuracy after attack: {(100 * (top5_accuracy_after_attack / total)):.4f}%')
    print(f'Average SSIM: {total_ssim / (total // batch_size):.4f}')
    print(f'Average PSNR: {total_psnr / (total // batch_size):.4f}')
    print(f'Check correct rate:{(100 * (total_check_rate / total)):.4f}%')
