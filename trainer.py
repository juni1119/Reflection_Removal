import os
from os.path import join


import random


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import random_split, Subset, DataLoader, ConcatDataset
from torch.optim.lr_scheduler import LambdaLR


import torchvision
from torchvision.utils import make_grid


from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchmetrics.image.psnr import PeakSignalNoiseRatio


from diffusion import Diffusion


from data import BaseDataset, TrainDataset, EvalDataset


from tqdm import tqdm


class Trainer():
    def __init__(self):
        self.root = os.path.expanduser("~/seongjun/ReflectionRemoval/datasets")


        self.train_valid_ratio = 0.9
        self.train_valid_seed = 42


        self.train_batch_size = 32


        self.num_workers = 4
        self.report_sample_num = 4
        self.report_sample_size = 128
        self.report_sample_per = 10


    def train(self, settings):
       
        settings['device'] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.settings_to_self(settings)


        self.diffusion = Diffusion(settings).to(self.device)
        self.ema_diffusion = Diffusion(settings).to(self.device)
        self.ema_diffusion.load_state_dict(self.diffusion.state_dict())


        self.setup_train()
        self.network_train()


        return
   
    def setup_train(self):
       
        train_dataset, valid_dataset = self.make_train_dataset()


        self.train_dataloader = DataLoader(train_dataset, batch_size=self.train_batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=True)
        self.valid_dataloader = DataLoader(valid_dataset, batch_size=3*self.train_batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)


        self.optimizer = optim.Adam(self.diffusion.parameters(), lr=self.lr)
        self.scheduler = LambdaLR(self.optimizer, lr_lambda= lambda step: min(step, 5000)/5000)
        self.iter_per_epoch = len(self.train_dataloader)
        self.epochs = (self.iters + self.iter_per_epoch - 1) // self.iter_per_epoch
       
        sample_batch = next(iter(self.valid_dataloader))[0]
        self.sample_M = (sample_batch[:self.report_sample_num] - 0.5) * 2.0 # ToTensor makes [0, 1] pixel value
        self.sample_M = self.sample_M.to(self.device)


        generator = torch.Generator().manual_seed(20200710)
        self.sample_x_T = torch.randn((self.report_sample_num, 3, self.report_sample_size, self.report_sample_size), generator=generator).to(self.device)


        return
   
    def make_train_dataset(self):
       
        natureM_root = join(self.root, "train/nature_T/M")
        natureT_root = join(self.root, "train/nature_T/T")
        pascalM_root = join(self.root, "train/pascal/M")
        pascalT_root = join(self.root, "train/pascal/T")
        real89M_root = join(self.root, "train/real89/M")
        real89T_root = join(self.root, "train/real89/T")


        nature = BaseDataset(natureM_root, natureT_root)
        real89 = BaseDataset(real89M_root, real89T_root)


        nature_total = len(nature)
        nature_train = int(nature_total * self.train_valid_ratio)
        nature_valid = nature_total - nature_train
        real89_total = len(real89)
        real89_train = int(real89_total * self.train_valid_ratio)
        real89_valid = real89_total - real89_train


        gen = torch.Generator().manual_seed(self.train_valid_seed)


        nature_train_subset, nature_valid_subset = random_split(nature, [nature_train, nature_valid], generator=gen)
        real89_train_subset, real89_valid_subset = random_split(real89, [real89_train, real89_valid], generator=gen)


        nature_train_dataset = Subset(TrainDataset(natureM_root, natureT_root), nature_train_subset.indices)
        nature_valid_dataset = Subset(EvalDataset(natureM_root, natureT_root), nature_valid_subset.indices)
        real89_train_dataset = Subset(TrainDataset(real89M_root, real89T_root), real89_train_subset.indices)
        real89_valid_dataset = Subset(EvalDataset(real89M_root, real89T_root), real89_valid_subset.indices)


        pascal_dataset = TrainDataset(pascalM_root, pascalT_root)


        train_dataset = ConcatDataset([nature_train_dataset, real89_train_dataset, pascal_dataset])
        valid_dataset = ConcatDataset([nature_valid_dataset, real89_valid_dataset])


        return train_dataset, valid_dataset


    def network_train(self):
       
        start_epoch = self.load_train_env()


        pbar = tqdm(total=self.epochs, desc="Epoch Progress", initial=start_epoch)
        for epoch in range(start_epoch, self.epochs):
            t_loss = self._train()
            v_loss, sample = self._valid(epoch)


            self.writer.add_scalar('Train Loss', t_loss, epoch)
            self.writer.add_scalar('Valid Loss', v_loss, epoch)
            if sample != None:
                sample = (sample / 2.0 + 0.5).clamp(0, 1)
                self.writer.add_images('Valid Images', sample, epoch)
           
            if epoch % 5 == 0:
                self.store_train_env(epoch)


            pbar.update(1)


        return


   
    def load_train_env(self):


        if self.resume:
            states = torch.load(self.point_path + '/last.pt')


            self.diffusion.load_state_dict(states['diffusion'])
            self.ema_diffusion.load_state_dict(states['ema_diffusion'])
            self.optimizer.load_state_dict(states['optimizer'])
            self.scheduler.load_state_dict(states['scheduler'])
            epoch = states['epoch']


        else:
            epoch = 0


        return epoch


    def store_train_env(self, epoch):
        last_path = self.point_path + '/last.pt'
        old_path = self.point_path + '/old.pt'


        last_states = {
            'diffusion': self.diffusion.state_dict(),
            'ema_diffusion': self.ema_diffusion.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'epoch': epoch+1,
        }


        if os.path.exists(old_path):
            os.remove(old_path)
        if os.path.exists(last_path):
            os.rename(last_path, old_path)
        torch.save(last_states, last_path)


        return


    def _train(self):
        self.diffusion.train()


        t_loss = 0.0
        for m, t in tqdm(self.train_dataloader, desc="Training", leave=False):
           
            m = (m - 0.5) * 2.0  # ToTensor makes [0, 1] pixel value
            m = m.to(self.device)
            t = (t - 0.5) * 2.0
            t = t.to(self.device)
            img = torch.cat((m, t), dim=1) # |M|T| -> ( T_t = f(T,t,eps) ) -> |M|T_t| & t  -> unet -> eps_pred


            self.optimizer.zero_grad()
            loss = self.diffusion(img)
            loss.backward()
            nn.utils.clip_grad_norm_(self.diffusion.parameters(), max_norm=1)
            self.optimizer.step()
            self.scheduler.step()


            t_loss += loss.item()


            self.update_ema(self.diffusion, self.ema_diffusion)
       
        t_loss = t_loss / len(self.train_dataloader)


        return t_loss


    def _valid(self, epoch):
        self.ema_diffusion.eval()


        v_loss = 0.0


        with torch.no_grad():
            for m, t in self.valid_dataloader:


                m = (m - 0.5) * 2.0  # ToTensor makes [0, 1] pixel value
                m = m.to(self.device)
                t = (t - 0.5) * 2.0
                t = t.to(self.device)
                img = torch.cat((m, t), dim=1)


                loss = self.ema_diffusion(img)
                v_loss += loss.item()


            v_loss = v_loss / len(self.valid_dataloader)


            if epoch % self.report_sample_per == 0:
                sample_M_x_T = torch.cat((self.sample_M, self.sample_x_T), dim=1)
                sample = self.ema_diffusion.sample(sample_M_x_T)
            else:
                sample = None


        return v_loss, sample
##########################


    def test(self, settings):


        settings['device'] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.settings_to_self(settings)


        eval_diffusion = Diffusion(settings)
        self.eval_diffusion = eval_diffusion.to(self.device)


        self.setup_test()
        self.network_test()


        return


    def setup_test(self):
       
        eval_dataset = self.make_test_dataset()
       
        self.eval_dataloader = DataLoader(eval_dataset, batch_size=3*self.train_batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)


        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)


        all_batches = list(self.eval_dataloader)
        sample_batch = all_batches[0]
        M_batch = sample_batch[0]
        T_batch = sample_batch[1]
        n = 7
        self.sample_M_test = (M_batch[n*self.report_sample_num:(n+1)*self.report_sample_num] - 0.5) * 2.0
        self.sample_M_test = self.sample_M_test.to(self.device)


        self.sample_T_test = (T_batch[n*self.report_sample_num:(n+1)*self.report_sample_num] - 0.5) * 2.0
        self.sample_T_test = self.sample_T_test.to(self.device)


        self.sample_x_T_test = torch.randn((self.report_sample_num, 3, self.report_sample_size, self.report_sample_size), device=self.device)


        return
   
    def make_test_dataset(self):
        test_dataset_root = join(self.root, "test")


        datasets = []


        for set_name in os.listdir(test_dataset_root):
            set_dir = join(test_dataset_root, set_name)
            if not os.path.isdir(set_dir):
                continue


            m_path = join(set_dir, "M")
            t_path = join(set_dir, "T")


            sub_set = EvalDataset(m_path, t_path)
            datasets.append(sub_set)
       
        eval_dataset = ConcatDataset(datasets)
        return eval_dataset
   
    def network_test(self):
       
        self.load_test_env()
        if self.image:
            sample_M_x_T_test = torch.cat((self.sample_M_test, self.sample_x_T_test), dim=1)
            t_0 = self._sample_in_chunks(sample_M_x_T_test, chunk=2)


            M = (self.sample_M_test / 2.0 + 0.5).clamp(0, 1).detach().cpu()
            T = (self.sample_T_test / 2.0 + 0.5).clamp(0, 1).detach().cpu()
            T_hat = (t_0 / 2.0 + 0.5).clamp(0, 1).detach().cpu()


            B = M.size(0)
            pairs = torch.cat([M, T, T_hat], dim=3)


            self.writer.add_images('Test Images (M | T | T_hat)', pairs, 0)
            self.writer.flush()


        else:
            lpips, psnr = self._eval()
       
            self.writer.add_scalar('Test lpips', lpips, 0)
            self.writer.add_scalar('Test psnr', psnr, 0)
            print(f'> [Stats.] | lpips: {lpips:.3f} | psnr: {psnr:.3f}')


        return


    def _sample_in_chunks(self, M_x_T, chunk=4):
        outs = []
        self.eval_diffusion.eval()
        with torch.no_grad():
            for i in range(0, M_x_T.size(0), chunk):
                outs.append(self.eval_diffusion.sample(M_x_T[i:i+chunk]))
        return torch.cat(outs, dim=0)


    def load_test_env(self):


        states = torch.load(self.point_path + '/last.pt', map_location=self.device)
        self.eval_diffusion.load_state_dict(states['ema_diffusion'])


        return


    def _eval(self):
        self.eval_diffusion.eval()


        iter = 0
        c, h, w = 3, self.report_sample_size, self.report_sample_size
        with torch.no_grad():
            for m, t in tqdm(self.eval_dataloader, desc="Testing", leave=False): # iterations = total sample num / batch size
               
                b = m.size(0)


                t = t.to(self.device) # [0, 1]
                m = (m.to(self.device) - 0.5) * 2.0 # [0, 1] -> [-1, 1]
                noise = torch.randn(b, c, h, w).to(self.device) # mean 0 (standard normal)
                m_noise = torch.cat((m, noise), dim=1)


                t_0 = self.eval_diffusion.sample(m_noise) # [-1, 1]
                t_0 = (t_0 / 2.0 + 0.5).clamp(0, 1) # [0, 1]
               
                self.lpips.update(t_0, t)
                self.psnr.update(t_0, t)


                iter += 1
           
        lpips = self.lpips.compute().item()
        psnr = self.psnr.compute().item()
       
        return lpips, psnr
   


    def settings_to_self(self, settings):
       
        for k, v in settings.items():
            setattr(self, k, v)
       
        return


    def update_ema(self, model, ema_model, decay=0.9999):
        model_dict = model.state_dict()
        ema_model_dict = ema_model.state_dict()


        for name, model_param in model_dict.items():
            ema_model_param = ema_model_dict[name]
            old = ema_model_param.data
            new = model_param.data
            ema_model_dict[name].data.copy_(old*decay + new*(1-decay))


        return
