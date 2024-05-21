import random
from reedsolo import RSCodec, ReedSolomonError
import numpy as np
from torchvision import transforms
from PIL import Image
import torch


#
#
#
#
#
#
#

class TamperDetection:
    def __init__(self, ecc_size=10):
        self.ecc_size = ecc_size

    # 将二进制序列转换为数组
    def seq_to_array(self, binary_sequence, width, length):
        array_size = width * length
        truncated_sequence = binary_sequence[:array_size]
        filled_sequence = truncated_sequence.ljust(array_size, str(0))
        binary_array = np.array(list(map(int, filled_sequence))).reshape(width, length)
        return binary_array

    # 将数组转换为二进制序列
    def array_to_seq(self, binary_array):
        flattened_array = binary_array.flatten()
        binary_sequence = ''.join(map(str, flattened_array))
        return binary_sequence

    # 编码图像为二进制流
    def encode(self, image_path):
        with open(image_path, 'rb') as f:
            image_bytes = bytearray(f.read())

        rs = RSCodec(self.ecc_size)
        encoded_bytes = rs.encode(image_bytes)
        binary_data = ''.join(format(byte, '08b') for byte in encoded_bytes)
        return binary_data

    # 检测篡改位置并生成二值图像
    def detect_tampering(self, binary_data):
        encoded_bytes = bytes(int(binary_data[i:i + 8], 2) for i in range(0, len(binary_data), 8))
        rs = RSCodec(self.ecc_size)

        check = rs.check(encoded_bytes)

        return check

    # 编码掩码为二进制流
    def enmask(self, img_pth, width, length):
        binary_flow = self.encode(image_path=img_pth)
        mask_ary = self.seq_to_array(binary_flow, width=width, length=length)
        mask_tensor = transforms.ToTensor()(mask_ary).to('cuda')
        return mask_tensor

    # 将二进制流解码为掩码并检测篡改
    def demask(self, perturbation, width=224, length=224):

        # print(perturbation)
        perturbation[perturbation != 0] = 1

        perturbation = perturbation.int()

        mask_arr = np.array(perturbation[0].cpu().detach())

        binary_flow = self.array_to_seq(mask_arr)

        check = self.detect_tampering(binary_flow)

        return check




