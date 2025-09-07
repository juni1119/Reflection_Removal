import random
from PIL import Image
from os import listdir
from os.path import join


import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torch.nn.functional as F


import torchvision.transforms.functional as TF


class BaseDataset(Dataset):
    def __init__(self, m_path, t_path):
        self.m_names = sorted(listdir(m_path))
        self.t_names = sorted(listdir(t_path))


        self.m_path = m_path
        self.t_path = t_path


    def __len__(self):
        return len(self.m_names)
   
    def __getitem__(self, idx):
        m = Image.open(join(self.m_path, self.m_names[idx])).convert("RGB")
        t = Image.open(join(self.t_path, self.t_names[idx])).convert("RGB")
        return m, t


class TrainDataset(Dataset):
    def __init__(self, m_path, t_path, crop_size=128):
        self.m_names = sorted(listdir(m_path))
        self.t_names = sorted(listdir(t_path))


        self.m_path = m_path
        self.t_path = t_path


        self.crop_size = crop_size
        self.totensor = transforms.ToTensor()
   
    def __len__(self):
        return len(self.m_names)


    def __getitem__(self, idx):
        m = self.totensor(Image.open(join(self.m_path, self.m_names[idx])).convert("RGB"))
        t = self.totensor(Image.open(join(self.t_path, self.t_names[idx])).convert("RGB"))
        H = m.shape[1]
        W = m.shape[2]


        if H <= W:
            H_target = self.crop_size
            W_target = round(W * (H_target / H))
        else:
            W_target = self.crop_size
            H_target = round(H * (W_target / W))


        m = m.unsqueeze(0)
        t = t.unsqueeze(0)
        m = F.interpolate(m, size=(H_target, W_target), mode='bilinear', align_corners=False)
        t = F.interpolate(t, size=(H_target, W_target), mode='bilinear', align_corners=False)
        m = m.squeeze(0)
        t = t.squeeze(0)


        params = transforms.RandomCrop.get_params(m, (self.crop_size, self.crop_size))


        m = TF.crop(m, *params)
        t = TF.crop(t, *params)


        if random.random() < 0.5:
            m = torch.flip(m, [2])
            t = torch.flip(t, [2])


        angle = random.randint(0,3)
        m = torch.rot90(m, angle, [1, 2])
        t = torch.rot90(t, angle, [1, 2])


        return m, t


class EvalDataset(Dataset):
    def __init__(self, m_path, t_path, crop_size=128):
        self.m_names = sorted(listdir(m_path))
        self.t_names = sorted(listdir(t_path))


        self.m_path = m_path
        self.t_path = t_path


        self.crop_size = crop_size
        self.totensor = transforms.ToTensor()


        self.center_crop =  transforms.CenterCrop(self.crop_size)
   
    def __len__(self):
        return len(self.m_names)


    def __getitem__(self, idx):
        m = self.totensor(Image.open(join(self.m_path, self.m_names[idx])).convert("RGB"))
        t = self.totensor(Image.open(join(self.t_path, self.t_names[idx])).convert("RGB"))
        H = m.shape[1]
        W = m.shape[2]


        if H <= W:
            H_target = self.crop_size
            W_target = round(W * (H_target / H))
        else:
            W_target = self.crop_size
            H_target = round(H * (W_target / W))


        m = m.unsqueeze(0)
        t = t.unsqueeze(0)
        m = F.interpolate(m, size=(H_target, W_target), mode='bilinear', align_corners=False)
        t = F.interpolate(t, size=(H_target, W_target), mode='bilinear', align_corners=False)
        m = m.squeeze(0)
        t = t.squeeze(0)


        m = self.center_crop(m)
        t = self.center_crop(t)


        return m, t

