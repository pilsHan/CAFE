import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from clip import load, tokenize
from .simple_tokenizer import SimpleTokenizer as _Tokenizer
from data.imagnet_prompts import imagenet_classes
from data.fewshot_datasets import fewshot_datasets
from data.cls_to_names import *

#from lavis.models import load_model_and_preprocess, load_model
#from lavis.processors.blip_processors import BlipCaptionProcessor

_tokenizer = _Tokenizer()

DOWNLOAD_ROOT = '~/.cache/clip'


class ClipImageEncoder(nn.Module):
    def __init__(self, device, arch="ViT-L/14", image_resolution=224, n_class=1000):
        super(ClipImageEncoder, self).__init__()
        clip, embed_dim, _ = load(arch, device=device, download_root=DOWNLOAD_ROOT)
        self.encoder = clip.visual
        del clip.transformer
        torch.cuda.empty_cache()

        self.cls_head = nn.Linear(embed_dim, n_class)

    @property
    def dtype(self):
        return self.encoder.conv1.weight.dtype

    def forward(self, image):
        x = self.encoder(image.type(self.dtype))
        output = self.cls_head(x)
        return output


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class PromptLearner(nn.Module):
    def __init__(self, clip_model, classnames, batch_size=None, n_ctx=16, ctx_init=None, ctx_position='end',
                 learned_cls=False):
        super().__init__()
        n_cls = len(classnames)
        self.learned_cls = learned_cls
        dtype = clip_model.dtype
        self.dtype = dtype
        self.device = clip_model.visual.conv1.weight.device
        ctx_dim = clip_model.ln_final.weight.shape[0]
        self.ctx_dim = ctx_dim
        self.batch_size = batch_size

        # self.ctx, prompt_prefix = self.reset_prompt(ctx_dim, ctx_init, clip_model)

        if ctx_init:
            # use given words to initialize context vectors
            print("Initializing the contect with given words: [{}]".format(ctx_init))
            ctx_init = ctx_init.replace("_", " ")
            if '[CLS]' in ctx_init:
                ctx_list = ctx_init.split(" ")
                split_idx = ctx_list.index("[CLS]")
                ctx_init = ctx_init.replace("[CLS] ", "")
                ctx_position = "middle"
            else:
                split_idx = None
            self.split_idx = split_idx
            n_ctx = len(ctx_init.split(" "))
            prompt = tokenize(ctx_init).to(self.device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            print("Random initialization: initializing a generic context")
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        self.prompt_prefix = prompt_prefix

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        # batch-wise prompt tuning for test-time adaptation
        if self.batch_size is not None:
            ctx_vectors = ctx_vectors.repeat(batch_size, 1, 1)  # (N, L, D)
        self.ctx_init_state = ctx_vectors.detach().clone()
        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        if not self.learned_cls:
            classnames = [name.replace("_", " ") for name in classnames]
            name_lens = [len(_tokenizer.encode(name)) for name in classnames]
            prompts = [prompt_prefix + " " + name + "." for name in classnames]
        else:
            print("Random initialization: initializing a learnable class token")
            cls_vectors = torch.empty(n_cls, 1, ctx_dim, dtype=dtype)  # assume each learnable cls_token is only 1 word
            nn.init.normal_(cls_vectors, std=0.02)
            cls_token = "X"
            name_lens = [1 for _ in classnames]
            prompts = [prompt_prefix + " " + cls_token + "." for _ in classnames]

            self.cls_init_state = cls_vectors.detach().clone()
            self.cls = nn.Parameter(cls_vectors)  # to be optimized

        tokenized_prompts = torch.cat([tokenize(p) for p in prompts]).to(self.device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        if self.learned_cls:
            self.register_buffer("token_suffix", embedding[:, 1 + n_ctx + 1:, :])  # ..., EOS
        else:
            self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

        self.ctx_init = ctx_init
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = ctx_position
        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.classnames = classnames
        self.clip_model = clip_model

    def reset(self):
        ctx_vectors = self.ctx_init_state
        self.ctx.copy_(ctx_vectors)  # to be optimized
        if self.learned_cls:
            cls_vectors = self.cls_init_state
            self.cls.copy_(cls_vectors)

    def reset_prompt(self, args, ent_interval, adv_dic, pesu_label):
        batch_ent = torch.sum(-pesu_label * torch.log(pesu_label + args.epsilon), dim=1).mean(0)
        batch_ent = batch_ent.numpy().tolist()
        # for i in range(len(adv_dic)):
        if (batch_ent >= ent_interval[0] and batch_ent < ent_interval[1]):
            newctx_con = adv_dic[0]
            print(newctx_con)
        elif (batch_ent >= ent_interval[1] and batch_ent < ent_interval[2]):
            newctx_con = adv_dic[1]
            print(newctx_con)
        elif (batch_ent >= ent_interval[2] and batch_ent < ent_interval[3]):
            newctx_con = adv_dic[2]
            print(newctx_con)
        elif (batch_ent >= ent_interval[3] and batch_ent < ent_interval[4]):
            newctx_con = adv_dic[3]
            print(newctx_con)
        elif (batch_ent >= ent_interval[4]):
            newctx_con = adv_dic[3]
            print(newctx_con)
        elif (batch_ent <= ent_interval[0]):
            newctx_con = adv_dic[0]
            print(newctx_con)
        # List_rd = classname
        # space = " "
        # indices = indices.squeeze(0).cpu().numpy().tolist()
        # newctx = [List_rd[i] for i in indices]
        # newctx_con = space.join(newctx)
        n_ctx = len(newctx_con.split(" "))
        prompt = tokenize(newctx_con).to(self.device)
        with torch.no_grad():
            embedding = self.clip_model.token_embedding(prompt).type(self.dtype)
        ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
        # self.ctx_init_state = torch.cat((ctx_vectors,self.ctx_init_state[n_ctx:self.ctx_init_state.shape[0],:].float()), 0)
        ctx_init_state_temp = torch.cat((self.ctx_init_state[0:2, :].float(), ctx_vectors), 0)
        self.ctx_init_state = torch.cat((ctx_init_state_temp, self.ctx_init_state[3:, :].float()), 0)
        # print(self.ctx_init_state.shape)
        # self.ctx_init_state = torch.cat((ctx_vectors,self.ctx_init_state[n_ctx:self.ctx_init_state.shape[0],:].float()), 0)
        # self.n_ctx = self.ctx_init_state.shape[0]
        # print(newctx_con)

    def reset_classnames(self, classnames, arch):
        self.n_cls = len(classnames)
        if not self.learned_cls:
            classnames = [name.replace("_", " ") for name in classnames]
            name_lens = [len(_tokenizer.encode(name)) for name in classnames]
            prompts = [self.prompt_prefix + " " + name + "." for name in classnames]
        else:
            cls_vectors = torch.empty(self.n_cls, 1, self.ctx_dim,
                                      dtype=self.dtype)  # assume each learnable cls_token is only 1 word
            nn.init.normal_(cls_vectors, std=0.02)
            cls_token = "X"
            name_lens = [1 for _ in classnames]
            prompts = [self.prompt_prefix + " " + cls_token + "." for _ in classnames]
            # TODO: re-init the cls parameters
            # self.cls = nn.Parameter(cls_vectors) # to be optimized
            self.cls_init_state = cls_vectors.detach().clone()
        tokenized_prompts = torch.cat([tokenize(p) for p in prompts]).to(self.device)

        clip, _, _ = load(arch, device=self.device, download_root=DOWNLOAD_ROOT)

        with torch.no_grad():
            embedding = clip.token_embedding(tokenized_prompts).type(self.dtype)

        self.token_prefix = embedding[:, :1, :]
        self.token_suffix = embedding[:, 1 + self.n_ctx:, :]  # CLS, EOS

        self.name_lens = name_lens
        self.tokenized_prompts = tokenized_prompts
        self.classnames = classnames

    def forward(self, init=None):
        # the init will be used when computing CLIP directional loss
        if init is not None:
            ctx = init
        else:
            ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        elif not ctx.size()[0] == self.n_cls:
            ctx = ctx.unsqueeze(1).expand(-1, self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix
        if self.batch_size is not None:
            # This way only works for single-gpu setting (could pass batch size as an argument for forward())
            prefix = prefix.repeat(self.batch_size, 1, 1, 1)
            suffix = suffix.repeat(self.batch_size, 1, 1, 1)

        if self.learned_cls:
            assert self.class_token_position == "end"
        if self.class_token_position == "end":
            if self.learned_cls:
                cls = self.cls
                prompts = torch.cat(
                    [
                        prefix,  # (n_cls, 1, dim)
                        ctx,  # (n_cls, n_ctx, dim)
                        cls,  # (n_cls, 1, dim)
                        suffix,  # (n_cls, *, dim)
                    ],
                    dim=-2,
                )
            else:
                prompts = torch.cat(
                    [
                        prefix,  # (n_cls, 1, dim)
                        ctx.to(self.device),  # (n_cls, n_ctx, dim)
                        suffix,  # (n_cls, *, dim)
                    ],
                    dim=-2,
                )
        elif self.class_token_position == "middle":
            # TODO: to work with a batch of prompts
            if self.split_idx is not None:
                half_n_ctx = self.split_idx  # split the ctx at the position of [CLS] in `ctx_init`
            else:
                half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i: i + 1, :, :]
                class_i = suffix[i: i + 1, :name_len, :]
                suffix_i = suffix[i: i + 1, name_len:, :]
                ctx_i_half1 = ctx[i: i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i: i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,  # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i: i + 1, :, :]
                class_i = suffix[i: i + 1, :name_len, :]
                suffix_i = suffix[i: i + 1, name_len:, :]
                ctx_i = ctx[i: i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,  # (1, name_len, dim)
                        ctx_i,  # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError

        return prompts

class Sigma(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.sigma = nn.Parameter(torch.Tensor(1))
        self.sigma.data.fill_(1)

class CustomCLIP(nn.Module):
    def __init__(self, device, classnames, batch_size, criterion='cosine', arch="ViT-L/14",
                 n_ctx=16, ctx_init=None, ctx_position='end', learned_cls=False):
        super().__init__()
#        clip_model, _, _ = load(arch, device=device, download_root=DOWNLOAD_ROOT)
        clip_model, _, _ = load(arch, device=device, download_root=DOWNLOAD_ROOT)
        self.prompt_learner = PromptLearner(clip_model, classnames, batch_size, n_ctx, ctx_init, ctx_position, learned_cls)
        # self.prompt_learner2 = PromptLearner(clip_model, classnames, batch_size, n_ctx, ctx_init, ctx_position, learned_cls)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        # self.text_features_zs = None
        # self.text_features_slow = self.text_encoder(self.prompt_learner(), self.tokenized_prompts)
        # self.text_features_slow = self.text_features_slow  / self.text_features_slow.norm(dim=-1, keepdim=True)

        self.text_feature_init()
        num_classes, dim = self.text_features_zs.size()
        
        # self.clip_fc = torch.nn.Linear(dim, num_classes, bias=True).to(device)
        # nn.init.zeros_(self.clip_fc.bias.data)
        # nn.init.eye_(self.clip_fc.weight.data)

        # self.zero_mlp = nn.Linear(dim, dim).to(device)
        # self.zero_mlp_text = nn.Linear(dim,dim).to(device)
        # nn.init.zeros_(self.zero_mlp.bias.data)
        # nn.init.eye_(self.zero_mlp.weight.data)
        # nn.init.zeros_(self.zero_mlp_text.bias.data)
        # nn.init.eye_(self.zero_mlp_text.weight.data)
        # # self.fc = torch.nn.Linear(dim, num_classes).to(device)
        
        # with torch.no_grad():
        #     p = self.prompt_learner()
        #     text_features = self.text_encoder(p, self.tokenized_prompts)
            #text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        # self.weight = nn.Parameter(text_features)
        # self.weight_bias = nn.Parameter(torch.zeros(1,num_classes)).cuda()

        # self.sigma = nn.Parameter(torch.Tensor(1), requires_grad=True).to(device)
        # self.sigma.data.fill_(1)

        # self.sigma= nn.ParameterList()
        # self.sigma.append(nn.Parameter(torch.FloatTensor([0.5])))
        # self.sigma = self.sigma.cuda()
        # self.sigma = Sigma().to(device)
        self.W_rand = None
        self.RP_dim = None
        self.embedder = None
        self.center = None

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        prompts = self.prompt_learner()
        # prompts2 = self.prompt_learner2()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)
        # text_features0 = self.text_encoder(prompts2, tokenized_prompts)

        #logits_zs =  self.clip_fc(image_features)

        #image_features = self.zero_mlp(image_features)
        # image_features = self.zero_mlp(F.relu(self.zero_mlp_text(image_features)))
        # image_features = image_features0
        # text_features = self.zero_mlp_text(text_features)
        #logits_zs = self.fc(image_features)
        # print("self.W_rand",self.W_rand)
        # if self.W_rand is not None:
        #     x = torch.nn.functional.relu(image_features @ self.W_rand)
        #
        #     # x = image_features @ self.W_rand
        #     # x = F.normalize(x - self.center.mean(dim=0))
        #     # x = F.normalize(image_features - self.center) #@ self.W_rand
        #     # image_features = torch.nn.functional.relu(image_features @ self.W_rand)
        #     # x = image_features @ self.W_rand
        #     # x = torch.nn.functional.relu(torch.tensor(image_features.detach().cpu().numpy()).float().cuda() @ self.W_rand)
        #     # x = torch.tensor(self.embedder.transform(image_features.detach().cpu().numpy())).float().cuda()
        #     # x = x / x.norm(dim=-1, keepdim=True)
        # else:
        #     x = None
        #
        # if self.center is not None :
        #     # x = image_features - self.center
        #     # x = F.normalize(x,p=2,dim=1)
        #     # logits_zs = self.clip_fc(x)
        #     # logits_zs = self.clip_fc(image_features - self.center)
        #     logits_zs = self.clip_fc(image_features)
        # else:
        #     x = None
        #     logits_zs = None

        # if self.W_rand is not None:
        #     logits_zs = self.clip_fc(x)
        # else:
        #     # logits_zs =  self.clip_fc(image_features)
        #     logits_zs = self.clip_fc(F.normalize(image_features - 0.6 * self.center))


        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        #image_features0 = self.zero_mlp(image_features)
        #image_features0 = image_features
        # image_features0 = image_features
        #image_features0 = image_features0 / image_features0.norm(dim=-1, keepdim=True)
        # image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        # text_features0 = text_features0 / text_features0.norm(dim=-1, keepdim=True)
        logit_scale = self.logit_scale.exp()
        #logits = logit_scale * image_features0.detach() @ text_features.t()
        # logits_slow = logit_scale * image_features @ text_features.detach().t()

        # logits = logit_scale * image_features @ text_features.t()

        logits = logit_scale * image_features @ text_features.t()
        logits_zs = logit_scale * image_features @ self.text_features_zs.t()#text_features.t()
        # logits_zs = image_features0 @ text_features.t().detach()

        # logits = logit_scale * F.linear(image_features, F.normalize(self.weight, p=2, dim=1)) + self.weight_bias
        # logits_slow = logit_scale * image_features @ text_features2.t()
        # logits_zs = logit_scale * image_features @ self.text_features_slow.t() #text_features0.t()
        # logits_zs = self.sigma.sigma * logits.detach()

        # logits_zs =  self.clip_fc(image_features)

        #logits = self.sigma.sigma.detach() * logits
        # with torch.no_grad():
        #    #  logits_zs = logit_scale * image_features @ self.text_features_zs.t()
        #    #  logits_slow = logit_scale * image_features @ self.text_features_slow.t()
        #    #  self.text_features_slow = self.text_features_slow * 0.99 + text_features * 0.01
        #    #
        #    #  self.text_features_slow = self.text_features_slow * 0.95 + text_features * 0.05
        #     self.text_features_slow = self.text_features_slow * 0.995 + text_features * 0.005
        #     self.text_features_slow = self.text_features_slow / self.text_features_slow.norm(dim=-1, keepdim=True)
            
        return logits, (image_features,text_features), logits_zs, image_features
        # if self.W_rand is not None:
        #     return logits, (x,text_features), logits_zs
        # else:
        #     return logits, (image_features,text_features), logits_zs
        # return logits, logits_slow, image_features

    def update(self, m=0.9):
        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        self.text_features_slow = self.text_features_slow * m + text_features * (1-m)
        self.text_features_slow = self.text_features_slow / self.text_features_slow.norm(dim=-1, keepdim=True)

    # def reset_classname(self,cfg):
    #     List_rd = []
    #     with open(cfg.name_file) as f:
    #         for line in f:
    #             List_rd.extend([i for i in line.split()])
    #     f.close()
    #     classnames = List_rd
    #     classnames = [name.replace("_", " ") for name in classnames]
    #     cfg.classname = classnames
        
    def text_feature_init(self):
        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        t_features = self.text_encoder(prompts, tokenized_prompts)
        text_features = []
        text_features.append(t_features / t_features.norm(dim=-1, keepdim=True))
        text_features = torch.stack(text_features, dim=0)
        self.text_features_zs = torch.mean(text_features, dim=0)
        self.text_features_slow = self.text_features_zs.clone()

class ClipTestTimeTuning(nn.Module):
    def __init__(self, device, classnames, batch_size, criterion='cosine', arch="ViT-L/14",
                 n_ctx=16, ctx_init=None, ctx_position='end', learned_cls=False):
        super(ClipTestTimeTuning, self).__init__()
        clip, _, _ = load(arch, device=device, download_root=DOWNLOAD_ROOT)
        self.image_encoder = clip.visual
        self.text_encoder = TextEncoder(clip)
        self.logit_scale = clip.logit_scale.data
        # prompt tuning
        self.prompt_learner = PromptLearner(clip, classnames, batch_size, n_ctx, ctx_init, ctx_position, learned_cls)
        self.criterion = criterion
        self.text_features_wd = None

    @property
    def dtype(self):
        return self.image_encoder.conv1.weight.dtype

    # restore the initial state of the prompt_learner (tunable prompt)
    def reset(self):
        self.prompt_learner.reset()

    def reset_classnames(self, classnames, arch):
        self.prompt_learner.reset_classnames(classnames, arch)

    def reset_prompt(self, args, ent_interval, adv_dic, pesu_label):
        self.prompt_learner.reset_prompt(args, ent_interval, adv_dic, pesu_label)

    def get_text_features(self):
        text_features = []
        prompts = self.prompt_learner()
        # torch.save(prompts, 'learned_prompts.pt')
        # torch.save(prompts, 'learned_tokenized.pt')
        tokenized_prompts = self.prompt_learner.tokenized_prompts
        t_features = self.text_encoder(prompts, tokenized_prompts)
        text_features.append(t_features / t_features.norm(dim=-1, keepdim=True))
        text_features = torch.stack(text_features, dim=0)

        return torch.mean(text_features, dim=0)

    def inference(self, image):
        with torch.no_grad():
            image_features = self.image_encoder(image.type(self.dtype))

        text_features = self.get_text_features()
        # text_features_save = text_features.clone().detach()
        # torch.save(text_features_save, 'learned_features.pt')
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()

        return logits, text_features

    def inference_with_updated_logits(self, logits_new):
        # with torch.no_grad():
        # image_features = self.image_encoder(image.type(self.dtype))
        # image_features = all_clip_feature_prompt
        text_features = self.get_text_features()
        # text_features_save = text_features.clone().detach()
        # torch.save(text_features_save, 'learned_features.pt')
        # image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # logit_scale = self.logit_scale.exp()
        # logits = logit_scale * image_features @ text_features.t()

        return logits_new, text_features

    def forward(self, input):
        if isinstance(input, Tuple):
            view_0, view_1, view_2 = input
            return self.contrast_prompt_tuning(view_0, view_1, view_2)
        elif len(input.size()) == 2:
            return self.directional_prompt_tuning(input)
        else:
            return self.inference(input)

def get_custom_clip(cfg, clip_arch, device, n_ctx, ctx_init, learned_cls=False):
    List_rd = []
    with open(cfg.name_file) as f:
        for line in f:
            List_rd.extend([i for i in line.split()])
    f.close()
    classnames = List_rd
    classnames = [name.replace("_", " ") for name in classnames]
    cfg.classname = classnames

    model = CustomCLIP(device, classnames, None, arch=clip_arch,
                               n_ctx=n_ctx, ctx_init=ctx_init, learned_cls=learned_cls)
                               
    model.eval()
    return model

def get_custom_blip(cfg, clip_arch, device, n_ctx, ctx_init, learned_cls=False):
    pass
    List_rd = []
    with open(cfg.name_file) as f:
        for line in f:
            List_rd.extend([i for i in line.split()])
    f.close()
    classnames = List_rd
    classnames = [name.replace("_", " ") for name in classnames]
    cfg.classname = classnames

    #model = CustomCLIP(device, classnames, None, arch=clip_arch,
    #                           n_ctx=n_ctx, ctx_init=ctx_init, learned_cls=learned_cls)

    # model, vis_processors, txt_processors = load_model_and_preprocess("blip_feature_extractor", model_type="base", is_eval=True, device=device)
    # model = load_model("blip2_t5_instruct", "flant5xl")
    model, vis_processors, _ = load_model_and_preprocess(name="blip2_vicuna_instruct", model_type="vicuna7b",
                                                         is_eval=True, device=device)
    # model = load_model("blip_feature_extractor", "vicuna7b")
    vis_processors = None
    # model, vis_processors, _ = load_model_and_preprocess("albef_feature_extractor", model_type="base", is_eval=True, device=device)
    #model, vis_processors, _ = load_model_and_preprocess("clip_feature_extractor", model_type="ViT-B-16", is_eval=True, device=device)

    # print("===============================")
    # print("BLIP temperature : ", model.temp)
    # print("AFLBEF temperature : ", model2.temp)
    # print("===============================")

    text_processor = BlipCaptionProcessor(prompt="A picture of ")
    cls_prompt = [text_processor(cls_nm) for cls_nm in classnames]
    return model, vis_processors, classnames
    
def get_coop(clip_arch, test_set, device, n_ctx, ctx_init, learned_cls=False):
    if test_set in fewshot_datasets:
        classnames = eval("{}_classes".format(test_set.lower()))
    elif test_set == 'bongard':
        if learned_cls:
            classnames = ['X', 'X']
        else:
            classnames = ['True', 'False']
    else:
        classnames = imagenet_classes

    model = ClipTestTimeTuning(device, classnames, None, arch=clip_arch,
                               n_ctx=n_ctx, ctx_init=ctx_init, learned_cls=learned_cls)

    return model
