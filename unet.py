import torch
import torch.nn as nn
import torch.nn.functional as F


class UNet(nn.Module):
    def __init__(self, settings, feature=64, repeat=2, depth=2, emb_expansion=4):
        super().__init__()
        self.T = settings['steps']
        self.repeat = repeat
        self.depth = depth
        in_channel = 6
        out_channel = feature


        self.emb = TimeEmbedding(self.T, feature, emb_expansion)
        emb_dimension = feature * emb_expansion


        self.enc = nn.ModuleList()
        for _ in range(depth):
            for _ in range(repeat):
                self.enc.append(Block(in_channel, out_channel, emb_dimension))
                in_channel = out_channel
            self.enc.append(DownSample())
            out_channel *= 2


        self.bottle = nn.ModuleList()
        for _ in range(repeat):
            self.bottle.append(Block(in_channel, out_channel, emb_dimension))
            in_channel = out_channel


        self.dec = nn.ModuleList()
        for _ in range(depth):
            self.dec.append(UpSample(out_channel))
            out_channel //= 2
            for _ in range(repeat):
                self.dec.append(Block(in_channel, out_channel, emb_dimension))
                in_channel = out_channel


        self.final = nn.Conv2d(out_channel, 3, kernel_size=1)


    def forward(self, x_t, t):
        z = x_t
        emb = self.emb(t)
        skips = list()


        for module in self.enc:
            if isinstance(module, Block):
                z = module(z, emb)
            else:
                skips.append(z)
                z = module(z)
       
        for module in self.bottle:
            z = module(z, emb)


        for module in self.dec:
            if not isinstance(module, Block):
                z = module(z)


                skip = skips.pop()
                if z.shape != skip.shape:
                    z = F.interpolate(z, size=skip.shape[2:], mode='bilinear', align_corners=False)
                z = torch.cat((z, skip), dim=1)
            else:
                z = module(z, emb)
       
        eps_pred = self.final(z)
        return eps_pred




class Block(nn.Module):
    def __init__(self, in_channel, out_channel, emb_channel):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.block_emb = nn.Sequential(
            nn.ReLU(),
            nn.Linear(emb_channel, out_channel)
        )
        self.block_out = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1)
        )


        self.is_match = in_channel == out_channel
        self.conv_residual = (
            nn.Conv2d(in_channel, out_channel, kernel_size=1)
            if not self.is_match else
            nn.Identity()
        )


        self.out_channel = out_channel


    def forward(self, x, emb):
        z = self.block(x)
        emb = self.block_emb(emb)
        emb = emb.reshape(x.shape[0], self.out_channel, 1, 1)
        z = self.block_out(emb + z)


        x = self.conv_residual(x)
        out = x + z
        return out
   


class DownSample(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.MaxPool2d(kernel_size=2, stride=2)
   
    def forward(self, x):
        return self.down(x)
   


class UpSample(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.up = nn.ConvTranspose2d(channel, channel // 2, kernel_size=2, stride=2)
   
    def forward(self, x):
        return self.up(x)
   


class TimeEmbedding(nn.Module):
    def __init__(self, T, dim, expansion):
        super().__init__()
        t_arange = torch.arange(T, dtype=torch.float)
        x = torch.log(torch.tensor(1e5)) / (dim//2 - 1)
        x = torch.exp(torch.arange(0, dim//2) * (-x))
        x = t_arange.reshape((-1, 1)) * x.reshape((1, -1))
        matrix_t_emb = torch.concat((torch.sin(x), torch.cos(x)), dim=1)


        if dim % 2 != 0:
            matrix_t_emb = F.pad(matrix_t_emb, pad=(0, 1))
       
        self.matrix_t_emb = nn.Embedding.from_pretrained(matrix_t_emb)


        self.linear1 = nn.Linear(dim, dim*expansion)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(dim*expansion, dim*expansion)


    def forward(self, t):
        t = t.long()
        emb = self.matrix_t_emb(t)
        emb = self.linear1(emb)
        emb = self.relu(emb)
        emb = self.linear2(emb)


        return emb
