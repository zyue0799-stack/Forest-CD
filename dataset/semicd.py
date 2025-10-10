from dataset.transform import *

from copy import deepcopy
import math
import numpy as np
import os
import random

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class SemiCDDataset(Dataset):
    def __init__(self, name, root, mode, size=None, id_path=None, nsample=None):
        self.name = name#数据集的名称
        self.root = root# 数据集的根目录
        self.mode = mode# train_l有标签的训练集 train_u无标签的训练集
        self.size = size#用于裁剪图像的大小
        self.pseudo_labels = {}  # 用于存储伪标签
        #id_path 存储样本 ID 列表的文件路径，通常用于训练模式



        if mode == 'train_l' or mode == 'train_u':
            with open(id_path, 'r') as f:
                self.ids = f.read().splitlines()#对于训练模式（'train_l' 或 'train_u'），读取给定的 ID 文件

            if mode == 'train_l' and nsample is not None:
                self.ids *= math.ceil(nsample / len(self.ids))
                #对于 'train_l' 模式，如果指定了样本数量 nsample，则将 ID 列表重复扩展至至少包含 nsample 个样本
                self.ids = self.ids[:nsample]
        else:
            with open('splits/%s/test.txt' % name, 'r') as f:
                self.ids = f.read().splitlines() #对于测试模式，加载测试集的 ID 列表

    def __getitem__(self, item):
        id = self.ids[item]
        #print(id)
        if self.pseudo_labels and id in self.pseudo_labels:
            # 从伪标签字典中加载对应的图像对和掩码
            imgA = Image.open(self.pseudo_labels[id]['imgA']).convert('RGB')
            imgB = Image.open(self.pseudo_labels[id]['imgB']).convert('RGB')
            mask = self.pseudo_labels[id]['mask']
        else:
            # 加载真实有标签数据
            imgA = Image.open(os.path.join(self.root, 'A', id)).convert('RGB')
            imgB = Image.open(os.path.join(self.root, 'B', id)).convert('RGB')
            mask = np.array(Image.open(os.path.join(self.root, 'label', id)))
        #print(mask)
        mask = mask / 255
        mask = Image.fromarray(mask.astype(np.uint8))
        #掩码被归一化为二值图像（0 和 1），并转换为 uint8 格式

        if self.mode == 'val':#在验证模式下，图像和掩码被归一化处理，并返回。
            imgA, mask = normalize(imgA, mask)
            imgB = normalize(imgB)
            return imgA, imgB, mask, id
        #在训练模式下，图像首先会随机缩放、裁剪并进行水平翻转，增强图像的多样性。
        imgA, imgB, mask = resize(imgA, imgB, mask, (0.8, 1.2))#调整图像大小
        imgA, imgB, mask = crop(imgA, imgB, mask, self.size)#随机裁剪
        imgA, imgB, mask = hflip(imgA, imgB, mask, p=0.5)#水平翻转

        if self.mode == 'train_l':
            #有标签时 对图像和掩码进行归一化，并返回
            imgA, mask = normalize(imgA, mask)
            imgB = normalize(imgB)
            return imgA, imgB, mask

        #对于无标签训练集（train_u），它会制作图像的多个增强版本
        imgA_w, imgB_w = deepcopy(imgA), deepcopy(imgB)#成原始图像的不同增强版本
        imgA_s1, imgA_s2 = deepcopy(imgA), deepcopy(imgA)
        imgB_s1, imgB_s2 = deepcopy(imgB), deepcopy(imgB)


        #对于增强图像，随机应用颜色抖动（ColorJitter）和模糊（blur）操作，然后生成 CutMix 框用于数据增强。
        if random.random() < 0.8:
            imgA_s1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(imgA_s1)
        imgA_s1 = blur(imgA_s1, p=0.5)#可能应用 ColorJitter（颜色抖动）和 blur（模糊）增强
        cutmix_box1 = obtain_cutmix_box(imgA_s1.size[0], p=0.5)#生成 CutMix 框 (cutmix_box)。
        
        if random.random() < 0.8:
            imgB_s1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(imgB_s1)
        imgB_s1 = blur(imgB_s1, p=0.5)

        if random.random() < 0.8:
            imgA_s2 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(imgA_s2)
        imgA_s2 = blur(imgA_s2, p=0.5)
        cutmix_box2 = obtain_cutmix_box(imgA_s2.size[0], p=0.5)

        if random.random() < 0.8:
            imgB_s2 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(imgB_s2)
        imgB_s2 = blur(imgB_s2, p=0.5)
        
        ignore_mask = Image.fromarray(np.zeros((mask.size[1], mask.size[0])))
        #创建 ignore_mask 用于标记掩码中需要忽略的区域
        ignore_mask = torch.from_numpy(np.array(ignore_mask)).long()
        mask = torch.from_numpy(np.array(mask)).long()
        ignore_mask[mask == 255] = 255
        #返回所有处理后的图像和掩码 返回多个增强版本的图像、忽略掩码和 CutMix 框。
        return normalize(imgA_w), normalize(imgB_w), normalize(imgA_s1), normalize(imgB_s1), \
            normalize(imgA_s2), normalize(imgB_s2), ignore_mask, cutmix_box1, cutmix_box2

    def update_with_pseudo_labels(self,id_path,pseudo_label_path):
        """
        加载新的伪标签并更新数据集
        """
        pseudo_labels = {}
        with open(id_path, 'r') as f:
            ids = f.read().splitlines()
        for idx, file_id in enumerate(ids):
            label_path = os.path.join(pseudo_label_path,file_id)
            imgA_path = os.path.join(self.root, 'A', file_id)
            imgB_path = os.path.join(self.root, 'B', file_id)

            if os.path.exists(label_path):
                label = np.array(Image.open(label_path))
                pseudo_labels[file_id] = {
                    'mask': label,
                    'imgA': imgA_path,
                    'imgB': imgB_path,
                }

        self.pseudo_labels = pseudo_labels
        print(f"已加载并更新 {len(pseudo_labels)} 个伪标签")

    def add_pseudo_labels_to_labeled(self, pseudo_labels, labeled_dataset):
        """
        将伪标签及其图像对加入到有标签数据集中
        :param pseudo_labels: dict, 伪标签的样本 ID、标签和图像路径
        :param labeled_dataset: SemiCDDataset, 当前有标签的数据集
        """
        for id, data in pseudo_labels.items():
            if id not in labeled_dataset.ids:  # 避免重复添加
                labeled_dataset.ids.append(id)  # 添加样本 ID
                labeled_dataset.pseudo_labels[id] = data  # 添加伪标签及对应图像路径

    def __len__(self):
        return len(self.ids)


