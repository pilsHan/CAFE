import torch
import torch.nn as nn
import numpy as np


class PadPrompter(nn.Module):
    def __init__(self, prompt_size, image_size):
        super(PadPrompter, self).__init__()
        pad_size = prompt_size
        image_size = image_size

        self.base_size = image_size - pad_size*2
        self.pad_up = torch.randn([1, 3, pad_size, image_size],device='cuda', requires_grad=True)
        self.pad_down = torch.randn([1, 3, pad_size, image_size], device='cuda', requires_grad=True)
        self.pad_left = torch.randn([1, 3, image_size - pad_size*2, pad_size], device='cuda', requires_grad=True)
        self.pad_right = torch.randn([1, 3, image_size - pad_size*2, pad_size], device='cuda', requires_grad=True)

    def forward(self, x):
        base = torch.zeros(1, 3, self.base_size, self.base_size).cuda()
        prompt = torch.cat([self.pad_left, base, self.pad_right], dim=3)
        prompt = torch.cat([self.pad_up, prompt, self.pad_down], dim=2)
        prompt = torch.cat(x.size(0) * [prompt])

        return x + prompt


class FixedPatchPrompter(nn.Module):
    def __init__(self, image_size, prompt_size):
        super(FixedPatchPrompter, self).__init__()
        self.isize = image_size
        self.psize = prompt_size
        #self.patch = nn.Parameter(torch.randn([1, 3, self.psize, self.psize]),True).cuda()
        self.patch = torch.randn([1,3,self.psize,self.psize],device='cuda', requires_grad=True)
        # self.patch = torch.zeros([1,3,self.psize,self.psize],device='cuda',requires_grad=True)

    def forward(self, x):
        prompt = torch.zeros([1, 3, self.isize, self.isize]).cuda()
        prompt[:, :, :self.psize, :self.psize] = self.patch
        prompt = prompt.expand(x.shape)
        # prompt = prompt / torch.norm(prompt)
        #print("x : ",torch.norm(x))
        #print("prompt : ", torch.norm(prompt))
        #print("prompt : ", self.patch)
        return x + prompt


class RandomPatchPrompter(nn.Module):
    def __init__(self, image_size, prompt_size):
        super(RandomPatchPrompter, self).__init__()
        self.isize = image_size
        self.psize = prompt_size
        self.patch = nn.Parameter(torch.randn([1, 3, self.psize, self.psize]))

    def forward(self, x):
        x_ = np.random.choice(self.isize - self.psize)
        y_ = np.random.choice(self.isize - self.psize)

        prompt = torch.zeros([1, 3, self.isize, self.isize]).cuda()
        prompt[:, :, x_:x_ + self.psize, y_:y_ + self.psize] = self.patch

        return x + prompt


def padding(args):
    return PadPrompter(args)


def fixed_patch(args):
    return FixedPatchPrompter(args)


def random_patch(args):
    return RandomPatchPrompter(args)

class ExpansiveVisualPrompt(nn.Module):
    def __init__(self, out_size, mask, init = 'zero', normalize=None):
        super(ExpansiveVisualPrompt, self).__init__()
        assert mask.shape[0] == mask.shape[1]
        in_size = mask.shape[0]
        self.out_size = out_size
        if init == "zero":
            self.program = torch.nn.Parameter(data=torch.zeros(3, out_size, out_size))
        elif init == "randn":
            self.program = torch.nn.Parameter(data=torch.randn(3, out_size, out_size))
        else:
            raise ValueError("init method not supported")
        self.normalize = normalize

        self.l_pad = int((out_size-in_size+1)/2)
        self.r_pad = int((out_size-in_size)/2)

        mask = np.repeat(np.expand_dims(mask, 0), repeats=3, axis=0)
        mask = torch.Tensor(mask)
        self.register_buffer("mask", F.pad(mask, (self.l_pad, self.r_pad, self.l_pad, self.r_pad), value=1))

    def forward(self, x):
        x = F.pad(x, (self.l_pad, self.r_pad, self.l_pad, self.r_pad), value=0) + torch.sigmoid(self.program) * self.mask
        if self.normalize is not None:
            x = self.normalize(x)
        return x
