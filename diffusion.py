import torch
import torch.nn as nn
import torch.nn.functional as F


from unet import UNet


class Diffusion(nn.Module):
    def __init__(self, settings):
        super().__init__()


        self.unet = UNet(settings)


        for k, v in settings.items():
            setattr(self, k, v)
       
        self.register_buffer("betas", torch.linspace(start=1e-4, end=2e-2, steps=self.steps))
        self.register_buffer("alphas", 1. - self.betas)
        self.register_buffer("alphas_bar", torch.cumprod(self.alphas, dim=0))
        self.register_buffer("sqrt_alphas_bar", torch.sqrt(self.alphas_bar))
        self.register_buffer("sqrt_one_minus_alphas_bar", torch.sqrt(1. - self.alphas_bar))
        self.register_buffer("one_over_sqrt_alphas", torch.sqrt(1. / self.alphas))
        self.register_buffer("betas_over_sqrt_one_minus_alphas_bar", self.betas / torch.sqrt(1. - self.alphas_bar))
        self.register_buffer("sigmas", torch.sqrt(self.betas))
   
    def extract(self, coeffs, step, dim):
        B, *_ = step.shape
        coeffs_step = torch.gather(coeffs, dim=0, index=step)
        return coeffs_step.reshape((B, *[1 for _ in range(dim - 1)]))


    def sample(self, x_T): # X_T = |M|noise| : (B,6,H,W)
        M, x_T = x_T[:, :3, :, :], x_T[:, 3:, :, :]
        B, *_ = x_T.shape
        dim = len(x_T.shape)
        x_t = x_T


        for t in reversed(range(self.steps)):
            step = t * x_t.new_ones((B, ), dtype=torch.int64)
            one_over_sqrt_alpha = self.extract(self.one_over_sqrt_alphas, step, dim)
            beta_over_sqrt_one_minus_alpha_bar = self.extract(self.betas_over_sqrt_one_minus_alphas_bar, step, dim)
            sigma = self.extract(self.sigmas, step, dim)
            M_x_t = torch.cat((M, x_t), dim=1)
            epsilon_pred = self.unet(M_x_t, step)
           
            if t > 0:
                z = torch.randn_like(x_t, device=x_t.device)
            else:
                z = 0


            x_t = one_over_sqrt_alpha * (x_t - beta_over_sqrt_one_minus_alpha_bar * epsilon_pred) + sigma * z
       
        x_0 = x_t
        return torch.clip(x_0, -1, 1)
   
    def forward(self, x_0):  # x_0 = |M|T| -> add noise only at T
        B, *_ = x_0.shape
        dim = len(x_0.shape)
        step = torch.randint(self.steps, size=(B, ), device=x_0.device)


        m_0 = x_0[:, :3]
        t_0 = x_0[:, 3:]


        sqrt_alpha_bar = self.extract(self.sqrt_alphas_bar, step, dim)
        sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alphas_bar, step, dim)


        epsilon = torch.randn_like(t_0)
        t_t = sqrt_alpha_bar * t_0 + sqrt_one_minus_alpha_bar * epsilon


        x_t = torch.cat([m_0, t_t], dim=1)
        epsilon_pred = self.unet(x_t, step)


        loss = F.mse_loss(epsilon_pred, epsilon, reduction='mean')
        return loss
