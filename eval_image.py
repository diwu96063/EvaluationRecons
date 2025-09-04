import cv2
import lpips
import torch
import warnings
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

warnings.filterwarnings('ignore')

if __name__ == '__main__':
    # read image
    img1 = cv2.imread('./data/origin.png')
    img2 = cv2.imread('./data/compressed.jpg')

    # check image size
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    # calculate PSNR
    psnr_value = psnr(img1, img2, data_range=255)
    print(f"\nPSNR: {psnr_value:.2f} dB")

    # calculate SSIM
    if len(img1.shape) == 3:
    # RGB image (h,w,3)
        ssim_value = ssim(img1, img2, data_range=255, channel_axis=2)
    else:
    # grey image
        ssim_value = ssim(img1, img2, data_range=255)
    print(f"\nSSIM: {ssim_value:.4f}")

    # calculate LPIPS
    loss_fn_alex = lpips.LPIPS(net='alex')
    loss_fn_vgg = lpips.LPIPS(net='vgg')

    image1_tensor = torch.tensor(np.array(img1)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    image2_tensor = torch.tensor(np.array(img2)).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    dis_alex = loss_fn_alex(image1_tensor, image2_tensor)
    dis_vgg = loss_fn_vgg(image1_tensor, image2_tensor)

    print(f"\nLPIPS distance of alex: {dis_alex.item():.4f}")
    print(f"\nLPIPS distance of vgg: {dis_vgg.item():.4f}")
