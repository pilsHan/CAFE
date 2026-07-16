import os.path as osp
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
from torchvision.transforms import RandAugment
from src.utils import loss, prompt_tuning, IID_losses
from src.models import network
from torch.utils.data import DataLoader
from src.data.data_list import * #ImageList_idx, ImageList_idx2,  ImageList_idx3
from sklearn.metrics import confusion_matrix
import clip
from src.utils.utils import *
from clip.custom_clip import get_custom_clip, get_custom_blip
from src.utils.rl_utils.ddpg import DDPG
from src.utils.rl_utils.rl_utils import ReplayBuffer
from PIL import Image, ImageFilter

from clip.prompters import FixedPatchPrompter, PadPrompter

from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid
from sklearn.kernel_approximation import RBFSampler

logger = logging.getLogger(__name__)


class MMD_loss(nn.Module):
    def __init__(self, kernel_mul = 2.0, kernel_num = 5):
        super(MMD_loss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None
        return
    def guassian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0])+int(target.size()[0])
        total = torch.cat([source, target], dim=0)

        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0-total1)**2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def forward(self, source, target):
        batch_size = int(source.size()[0])
        kernels = self.guassian_kernel(source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num, fix_sigma=self.fix_sigma)
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        loss = torch.mean(XX + YY - XY -YX)
        return loss

def data_load(cfg):
    ## prepare data
    dsets = {}
    dset_loaders = {}
    train_bs = cfg.TEST.BATCH_SIZE
    txt_tar = open(cfg.t_dset_path).readlines()
    txt_test = open(cfg.test_dset_path).readlines()
    txt_src = open(cfg.s_dset_path).readlines()

    if not cfg.DA == 'uda':
        label_map_s = {}
        for i in range(len(cfg.src_classes)):
            label_map_s[cfg.src_classes[i]] = i

        new_tar = []
        for i in range(len(txt_tar)):
            rec = txt_tar[i]
            reci = rec.strip().split(' ')
            if int(reci[1]) in cfg.tar_classes:
                if int(reci[1]) in cfg.src_classes:
                    line = reci[0] + ' ' + str(label_map_s[int(reci[1])]) + '\n'
                    new_tar.append(line)
                else:
                    line = reci[0] + ' ' + str(len(label_map_s)) + '\n'
                    new_tar.append(line)
        
        txt_tar = new_tar.copy()
        txt_test = txt_tar.copy()

    dsets["target"] = ImageList_idx2(txt_tar, transform=image_train(), transform2=image_train1())
    dset_loaders["target"] = DataLoader(dsets["target"], batch_size=train_bs, shuffle=True, num_workers=cfg.NUM_WORKERS, drop_last=False)
    dsets["test"] = ImageList_idx2(txt_test, transform=image_test(), transform2=image_test1())
    dset_loaders["test"] = DataLoader(dsets["test"], batch_size=train_bs*3, shuffle=False, num_workers=cfg.NUM_WORKERS, drop_last=False)
    dsets["source"] = ImageList_idx2(txt_src, transform=image_test(), transform2=image_test1())
    dset_loaders["source"] = DataLoader(dsets["source"],batch_size=train_bs*3, shuffle=False, num_workers=cfg.NUM_WORKERS, drop_last=False)
    return dset_loaders, txt_tar


def image_test(resize_size=256, crop_size=224, alexnet=False):
    if not alexnet:
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
    else:
        normalize = Normalize(meanfile='./ilsvrc_2012_mean.npy')
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        normalize
    ])

def image_test1(resize_size=256, crop_size=224, alexnet=False):
    if not alexnet:
        normalize = transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                                         std=[0.26862954, 0.26130258, 0.27577711])
    else:
        normalize = Normalize(meanfile='./ilsvrc_2012_mean.npy')
    return transforms.Compose([
        transforms.Resize(crop_size, interpolation=Image.BICUBIC),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        normalize
    ])

def image_train(resize_size=256, crop_size=224, alexnet=False):
    if not alexnet:
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
    else:
        normalize = Normalize(meanfile='./ilsvrc_2012_mean.npy')
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ])

def image_train1(resize_size=256, crop_size=224, alexnet=False):
    if not alexnet:
        normalize = transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                                         std=[0.26862954, 0.26130258, 0.27577711])
    else:
        normalize = Normalize(meanfile='./ilsvrc_2012_mean.npy')
    return transforms.Compose([
        transforms.Resize(crop_size, interpolation=Image.BICUBIC),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        normalize
    ])


def lr_scheduler(optimizer, iter_num, max_iter, gamma=10, power=0.75):
    decay = (1 + gamma * iter_num / max_iter) ** (-power)
    for param_group in optimizer.param_groups:
        param_group['lr'] = param_group['lr0'] * decay
        param_group['weight_decay'] = 1e-3
        param_group['momentum'] = 0.9
        param_group['nesterov'] = True
    return optimizer

def cal_acc(cfg ,loader, netF, netB, netC, flag, clip_model, conf, netF_src=None, netB_src=None, netC_src=None, W_rand= None, lamb=None, prompter=None):
    start_test = True
    with torch.no_grad():
        iter_test = iter(loader)
        for i in range(len(loader)):
            data = next(iter_test)
            inputs, inputs_clip = data[0]
            labels = data[1]
            inputs = inputs.cuda()
            inputs_clip = inputs_clip.cuda()
            feas = netB(netF(inputs))
            outputs = netC(feas)

            if netC_src is not None:
                feas2 = torch.nn.functional.relu(feas @ netC_src.W_rand)
                outputs2 = netC_src(netB_src(netF_src(inputs)))
            clip, features, clip_zs, _ = clip_model(inputs_clip)
                
            image_feature , text_feature = features
            if start_test:
                all_output = outputs.float().cpu()
                all_fea = feas.float().cpu()
                all_fea2 = feas2.float().cpu()
                all_label = labels.float()
                all_clip = clip.float().cpu()
                all_clip_zs = clip_zs.float().cpu()
                all_image_feature = image_feature.float().cpu()
                start_test = False
                if netC_src is not None:
                    all_output2 = outputs2.float().cpu()
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_fea = torch.cat((all_fea, feas.float().cpu()), 0)
                all_fea2 = torch.cat((all_fea2, feas2.float().cpu()), 0)
                all_label = torch.cat((all_label, labels.float()), 0)
                all_clip = torch.cat((all_clip, clip.float().cpu()), 0)
                all_clip_zs = torch.cat((all_clip_zs, clip_zs.float().cpu()), 0)
                all_image_feature = torch.cat((all_image_feature, image_feature.float().cpu()), 0)
                if netC_src is not None:
                    all_output2 = torch.cat((all_output2, outputs2.float().cpu()), 0)

    if conf is not None :
       _, predict = torch.max(nn.Softmax(dim=1)(all_output), 1)
    else:
        conf, predict = torch.max(nn.Softmax(dim=1)(all_output), 1)

    conf, predict = torch.max(nn.Softmax(dim=1)(all_output), 1)
    
    if cfg.DA == 'oda':
        softmax_out  = nn.Softmax(dim=1)(all_output)
        softmax_clip = nn.Softmax(dim=1)(all_clip)
        softmax_zs   = nn.Softmax(dim=1)(all_clip_zs)
        softmax_out = torch.cat((softmax_out[:,:cfg.class_num],softmax_out[:,cfg.class_num:].sum(dim=1, keepdim=True)),1)
        softmax_clip = torch.cat((softmax_clip[:, :cfg.class_num], softmax_clip[:, cfg.class_num:].sum(dim=1, keepdim=True)), 1)
        softmax_clip_zs = torch.cat((softmax_zs[:, :cfg.class_num], softmax_zs[:, cfg.class_num:].sum(dim=1, keepdim=True)), 1)

        _, predict =      torch.max(softmax_out, 1)
        _, predict_clip = torch.max(softmax_clip, 1)
        conf_clip, predict_zs = torch.max(softmax_clip_zs, 1)
    else:
        _, predict_clip = torch.max(all_clip, 1)
        _, predict = torch.max(nn.Softmax(dim=1)(all_output), 1)
        if netC_src is not None:
            _, predict2 = torch.max(nn.Softmax(dim=1)(all_output2), 1)
        conf_clip, predict_zs = torch.max(all_clip_zs, 1)
    
    accuracy = torch.sum(torch.squeeze(predict).float() == all_label).item() / float(all_label.size()[0])
    accuracy_clip = torch.sum(torch.squeeze(predict_clip).float() == all_label).item() / float(all_label.size()[0])
    accuracy_zs = torch.sum(torch.squeeze(predict_zs).float() == all_label).item() / float(all_label.size()[0])
    if netC_src is not None:
        accuracy2 = torch.sum(torch.squeeze(predict2).float() == all_label).item() / float(all_label.size()[0])
    mean_ent = torch.mean(loss.Entropy(nn.Softmax(dim=1)(all_output))).cpu().data.item()

    if flag:
        matrix = confusion_matrix(all_label, torch.squeeze(predict).float())
        acc = matrix.diagonal() / matrix.sum(axis=1) * 100
        aacc = acc.mean()
        aa = [str(np.round(i, 2)) for i in acc]
        acc = ' '.join(aa)
        
        matrix2 = confusion_matrix(all_label, torch.squeeze(predict_clip).float())
        acc2 = matrix2.diagonal() / matrix2.sum(axis=1) * 100
        aacc2 = acc2.mean()
        aa2 = [str(np.round(i, 2)) for i in acc2]
        acc2 = ' '.join(aa2)

        return aacc, acc, aacc2, acc2, conf
    else:
        if netC_src is not None:
            return accuracy * 100, mean_ent , accuracy_clip * 100, accuracy_zs * 100, conf, accuracy2 * 100
        else:
            return accuracy * 100, mean_ent, accuracy_clip * 100, accuracy_zs * 100, conf

def op_copy(optimizer):
    for param_group in optimizer.param_groups:
        param_group['lr0'] = param_group['lr']
    return optimizer


def print_cfg(cfg):
    s = "==========================================\n"
    for arg, content in cfg.__dict__.items():
        s += "{}:{}\n".format(arg, content)
    return s

def init_weights(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1 or classname.find('ConvTranspose2d') != -1:
        nn.init.kaiming_uniform_(m.weight)
        nn.init.zeros_(m.bias)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
    elif classname.find('Linear') != -1:
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)
        
def train_target(cfg):
    clip_model = get_custom_clip(cfg, cfg.CAFE.ARCH, int(cfg.GPU_ID), cfg.DIFO.N_CTX, cfg.DIFO.CTX_INIT)
    dset_loaders, dsets = data_load(cfg)
    ## set base network
    if cfg.MODEL.ARCH[0:3] == 'res':
        netF = network.ResBase(res_name=cfg.MODEL.ARCH).cuda()
    elif cfg.MODEL.ARCH[0:3] == 'vgg':
        netF = network.VGGBase(vgg_name=cfg.MODEL.ARCH).cuda()


    netB = network.feat_bottleneck(type='bn', feature_dim=netF.in_features, bottleneck_dim=cfg.bottleneck).cuda()
    netC = network.feat_classifier(type='wn', class_num=cfg.class_num, bottleneck_dim=cfg.bottleneck).cuda()
    netC.eval()
    for k, v in netC.named_parameters():
        v.requires_grad = False
    modelpath = cfg.output_dir_src + '/source_F.pt'
    netF.load_state_dict(torch.load(modelpath))
    modelpath = cfg.output_dir_src + '/source_B.pt'
    netB.load_state_dict(torch.load(modelpath))
    modelpath = cfg.output_dir_src + '/source_C.pt'
    netF_src = copy.deepcopy(netF)
    netB_src = copy.deepcopy(netB)

    netF_src.eval()
    netB_src.eval()

    param_group = []
    
    if cfg.DA == "oda":
        ckptc = torch.load(modelpath, map_location=torch.device('cpu'))
        with torch.no_grad():
            netC.fc.bias[:25] = ckptc["fc.bias"]
            netC.fc.weight_g[:25,:] = ckptc["fc.weight_g"]
            netC.fc.weight_v[:25,:] = ckptc["fc.weight_v"]

        for k, v in netC.named_parameters():
            if cfg.OPTIM.LR_DECAY1 > 0:
                param_group += [{'params': v, 'lr': cfg.OPTIM.LR * cfg.OPTIM.LR_DECAY2}]
            else:
               v.requires_grad = False
    else:
        netC.load_state_dict(torch.load(modelpath))
        netC_src = network.cosine_classifier(class_num=cfg.class_num, bottleneck_dim=cfg.bottleneck).cuda()
        netC_src.weight.data = F.normalize(netC.fc.weight_v.data, p=2, dim=1)
    
    for k, v in netF.named_parameters():
        if cfg.OPTIM.LR_DECAY1 > 0:
            param_group += [{'params': v, 'lr': cfg.OPTIM.LR * cfg.OPTIM.LR_DECAY1}]
        else:
            v.requires_grad = False

    for k, v in netB.named_parameters():
        if cfg.OPTIM.LR_DECAY2 > 0:
            param_group += [{'params': v, 'lr': cfg.OPTIM.LR * cfg.OPTIM.LR_DECAY2}]
        else:
            v.requires_grad = False

    for k, v in clip_model.prompt_learner.named_parameters():
       if "ctx" in k:
           v.requires_grad = True
           param_group += [{'params': v, 'lr': 1 * cfg.OPTIM.LR * cfg.OPTIM.LR_DECAY1}]
    
    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)

    netF.eval()
    netB.eval()
    netC.eval()
    loader = dset_loaders["target"]    
    with torch.no_grad():
        confidence, confidence_clip, nearest_source, nearest_clip, topk_idx, topk_clip = obtain_nearest(loader, netF, netB, netC, clip_model)
    num_sample = len(loader.dataset)
    score_bank = torch.randn(num_sample, 512).cuda()
    clip_bank2 = torch.randn(num_sample)
    with torch.no_grad():
        iter_test = iter(loader)
        for i in range(len(loader)):
            data = next(iter_test)
            inputs, inputs_clip = data[0]
            labels = data[1]
            indx = data[-1]
            inputs = inputs.cuda()
            inputs_clip = inputs_clip.cuda()
            outputs = netB(netF(inputs))
            score_bank[indx] = outputs.detach().clone()
            outputs = netC(outputs)
            outputs = nn.Softmax(dim=1)(outputs)
            logits_zs, features, _, _ = clip_model(inputs_clip)
            clip_bank2[indx] =  torch.max(confidence_clip[indx].reshape(-1,1).cuda() * F.softmax(logits_zs,1) + confidence[indx].reshape(-1,1).cuda() * outputs,dim=1)[1].cpu().float()
    M = 1000
    ridge = 1000
    netC_src.weight = nn.Parameter(
        torch.Tensor(cfg.class_num, M).cuda())
    netC_src.RP_dim = M
    W_rand = torch.randn(512, M).cuda()
    netC_src.W_rand = W_rand
    Q = torch.zeros(M, cfg.class_num)
    G = torch.zeros(M, M)
    Y = target2onehot(clip_bank2, cfg.class_num)
    Features_h = F.relu(score_bank.cpu() @ W_rand.cpu())
    Q = Q + Features_h.T @ Y
    G = G + Features_h.T @ Features_h
    Wo = torch.linalg.solve(G + ridge * torch.eye(G.size(dim=0)), Q).T 
    netC_src.weight.data = Wo[0: netC_src.weight.data.shape[0], :].cuda()
    max_iter = cfg.TEST.MAX_EPOCH * len(dset_loaders["target"])
    interval_iter = max_iter // cfg.TEST.INTERVAL
    iter_num = 0
    text_features = None
    conf = None

    acc_s_te, _, acc_fast, acc_zs, conf, acc_s_te2 = cal_acc(cfg, dset_loaders['test'], netF, netB, netC, False, clip_model, conf, netF_src=netF_src, netB_src=netB_src, netC_src=netC_src)
    log_str = 'Task: {}, Iter:{}/{}; Accuracy = {:.2f}%'.format(cfg.name, iter_num, max_iter,acc_s_te)
    log_str1 = 'CLF : {}, Iter:{}/{}; Accuracy = {:.2f}%'.format(cfg.name, iter_num, max_iter,acc_s_te2)
    log_str2 = 'CLIP: Iter:{}/{}; Fast = {:.2f}%, Zeroshot = {:.2f}%;'.format(iter_num, max_iter,acc_fast,acc_zs)
    
    logger.info(log_str)
    logger.info(log_str1)
    logger.info(log_str2)
    
    acc_s_te1, _, acc_fast1, acc_zs1, _, acc_s_te12 = cal_acc(cfg, dset_loaders['source'], netF, netB, netC, False, clip_model, conf, netF_src=netF_src, netB_src=netB_src, netC_src=netC_src)
    log_strs = 'Source, Iter:{}/{}; Accuracy = {:.2f}%'.format(iter_num, max_iter, acc_s_te1)
    log_strs1 = 'CLF-S, Iter:{}/{}; Accuracy = {:.2f}%'.format(iter_num, max_iter, acc_s_te12)
    log_strs2 = 'CLIP-S : Iter:{}/{}; Fast = {:.2f}%, Zeroshot = {:.2f}%;'.format(iter_num, max_iter, acc_fast1, acc_zs1)
    logger.info(log_strs)
    logger.info(log_strs1)
    logger.info(log_strs2)
    
    netF.train()
    netB.train()
    print("# of target data : ", len(dsets))
    TVD = []
    ACC_TAR = []
    ACC_CLIP = []
    ACC_RP = []
    while iter_num < max_iter:
        try:
            (inputs_test, inputs_test_s), labels, tar_idx = next(iter_test)

        except:
            iter_test = iter(dset_loaders["target"])
            (inputs_test, inputs_test_s), labels, tar_idx = next(iter_test)

        if inputs_test.size(0) == 1:
            continue

        iter_num += 1
        lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)
        inputs_test = inputs_test.cuda()
        inputs_test_s = inputs_test_s.cuda()
        labels = labels.cuda()
        onehot_labels = target2onehot(labels, cfg.class_num)
        features_test = netB(netF(inputs_test))
        outputs_test = netC(features_test)
        outputs_test2 = netC_src(score_bank[tar_idx].detach())
        outputs_src = netC(score_bank[tar_idx]).detach()
        softmax_out = nn.Softmax(dim=1)(outputs_test)
        logits_fast, features, logits_zs, feature_zs = clip_model(inputs_test_s)
        softmax_clip = nn.Softmax(dim=1)(logits_fast)
        image_feature, text_feature = features

        with torch.no_grad():
            conf_s = confidence[tar_idx].cuda()
            conf_c = confidence_clip[tar_idx].cuda()

        lamb = iter_num / max_iter

        c1, pred_c2t = torch.max(nn.Softmax(dim=1)(logits_fast) * (1-lamb) + softmax_out * lamb, dim=1)
        c2, pred_t2c = torch.max(nn.Softmax(dim=1)(logits_fast) * lamb + softmax_out * (1-lamb), dim=1)
        
        classifier_loss = nn.CrossEntropyLoss()(outputs_test, pred_c2t.detach())
        classifier_loss += nn.CrossEntropyLoss()(logits_fast, pred_t2c.detach())

        k = cfg.CAFE.GENT_PAR
        z = cfg.CAFE.SDM_PAR
        delta = cfg.CAFE.CKT_PAR

        classifier_loss += z * (conf_s.reshape(-1,1) * nn.MSELoss(reduction="none")(features_test, score_bank[tar_idx].detach())).mean()
        
        msoftmax = nn.Softmax(dim=1)(logits_fast).mean(dim=0)
        gentropy_loss = torch.sum(-msoftmax * torch.log(msoftmax + cfg.DIFO.EPSILON))
        classifier_loss -= delta * gentropy_loss
        msoftmax = softmax_out.mean(dim=0)
        gentropy_loss = torch.sum(-msoftmax * torch.log(msoftmax + cfg.DIFO.EPSILON))
        classifier_loss -= delta * gentropy_loss

        for i in range(outputs_test2.shape[0]):
            outputs_test[i,outputs_test.argsort(dim=1,descending=True)[0][0]] = float('-inf')
            outputs_test_2t = outputs_test2.detach().clone()
            outputs_test_2t[i,outputs_test.argsort(dim=1,descending=True)[0][0]] = float('-inf')
            
        for i in range(outputs_test2.shape[0]):
            logits_fast[i,logits_fast.argsort(dim=1,descending=True)[0][0]] = float('-inf')
            outputs_test_2c = outputs_test2.detach().clone()
            outputs_test_2c[i,logits_fast.argsort(dim=1,descending=True)[0][0]] = float('-inf')

        classifier_loss += k * (IID_losses.IID_loss(F.softmax(outputs_test, dim=1), F.softmax(40 * outputs_test_2t.detach(), dim=1))).sum()
        classifier_loss += k * (IID_losses.IID_loss(F.softmax(logits_fast, dim=1), F.softmax(40 * outputs_test_2c.detach(), dim=1))).sum()
        
        if iter_num % interval_iter == 0:
            netF.eval()
            netB.eval()
            
            with torch.no_grad():
                iter_test = iter(loader)
                for i in range(len(loader)):
                    data = next(iter_test)
                    inputs, inputs_clip = data[0]
                    indx = data[-1]
                    inputs = inputs.cuda()
                    inputs_clip = inputs_clip.cuda()
                    outputs = netB(netF(inputs))
                    outputs = netC(outputs)
                    outputs = nn.Softmax(dim=1)(outputs)
                    logits_fast, features, _, _ = clip_model(inputs_clip)
                    clip_bank2[indx] = torch.max(confidence_clip[indx].reshape(-1, 1).cuda() * F.softmax(logits_fast, 1) + confidence[indx].reshape(-1, 1).cuda() * outputs, dim=1)[1].cpu().float()

                Q = torch.zeros(M, cfg.class_num)
                Y = target2onehot(clip_bank2, cfg.class_num)
                Q = Q + Features_h.T @ Y
                Wo = torch.linalg.solve(G + ridge * torch.eye(G.size(dim=0)), Q).T
                netC_src.weight.data = Wo[0: netC_src.weight.data.shape[0], :].cuda()
            netF.train()
            netB.train()
            
        
        optimizer.zero_grad()
        classifier_loss.backward()
        optimizer.step()

        if iter_num % interval_iter == 0 or iter_num == max_iter:
            netF.eval()
            netB.eval()
            netC.eval()
            if cfg.SETTING.DATASET == 'VISDA-C':
                acc_s_te, acc_list, acc_clip, acc_clip_list, conf = cal_acc(cfg, dset_loaders['test'], netF, netB, netC, True, clip_model, conf, netF_src=netF_src, netB_src=netB_src, netC_src=netC_src)
                log_str = 'Task: {}, Iter:{}/{}; Accuracy = {:.2f}%;loss ={}'.format(cfg.name, iter_num, max_iter,
                                                                                     acc_s_te,
                                                                                     classifier_loss) + '\n' + acc_list
                log_str2 = 'CLIP : Iter:{}/{}; CLIP Acc = {:.2f}%;'.format(iter_num, max_iter, acc_clip) + '\n' +acc_clip_list
                
                
                acc_s_te1, acc_list1, acc_clip1, acc_clip_list1, conf1 = cal_acc(cfg, dset_loaders['source'], netF, netB, netC, True, clip_model, conf, netF_src=netF_src, netB_src=netB_src, netC_src=netC_src)
                
                
                acc_s_te2, acc_list2, acc_clip2, acc_clip_list2, conf2 = cal_acc(cfg, dset_loaders['test'], netF, netB, netC_src, True, clip_model, conf, netF_src=netF_src, netB_src=netB_src, netC_src=netC_src)
                      
                log_str4 = 'Source: {}, Iter:{}/{}; Accuracy = {:.2f}%;'.format(cfg.name, iter_num, max_iter, acc_s_te1) + '\n' + acc_list1
                
                log_str3 = 'CLF: {}, Iter:{}/{}; Accuracy = {:.2f}%;'.format(cfg.name, iter_num, max_iter, acc_s_te2) + '\n' + acc_list2
                
                logger.info(log_str)
                logger.info(log_str2)
                logger.info(log_str3)
                logger.info(log_str4)
                
            else:
                acc_s_te, _, acc_fast, acc_zs, conf, acc_s_te2 = cal_acc(cfg, dset_loaders['test'], netF, netB, netC, False, clip_model, conf, netF_src=netF_src, netB_src=netB_src, netC_src=netC_src)
                log_str = 'Task: {}, Iter:{}/{}; Accuracy = {:.2f}%;loss ={}'.format(cfg.name, iter_num, max_iter, acc_s_te, classifier_loss)
                log_str3 = 'CLF: {}, Iter:{}/{}; Accuracy = {:.2f}%;'.format(cfg.name, iter_num, max_iter, acc_s_te2)
                log_str2 = 'CLIP : Iter:{}/{}; Fast = {:.2f}%, Zeroshot = {:.2f}%;'.format(iter_num, max_iter, acc_fast, acc_zs)

                acc_s_te1, _, acc_fast1, acc_zs1, _, acc_s_te3 = cal_acc(cfg, dset_loaders['source'], netF, netB, netC, False, clip_model, conf, netF_src=netF_src, netB_src=netB_src, netC_src=netC_src)
                log_strs = 'Source, Iter:{}/{}; Accuracy = {:.2f}%'.format(iter_num, max_iter, acc_s_te1)
                log_strs3 = 'CLF-S, Iter:{}/{}; Accuracy = {:.2f}%'.format(iter_num, max_iter, acc_s_te3)
                log_strs2 = 'CLIP-S : Iter:{}/{}; Fast = {:.2f}%, Zeroshot = {:.2f}%;'.format(iter_num, max_iter,  acc_fast1, acc_zs1)

                logger.info(log_str)
                logger.info(log_str3)
                logger.info(log_str2)

                logger.info(log_strs)
                logger.info(log_strs3)
                logger.info(log_strs2)

            netF.train()
            netB.train()

    if cfg.ISSAVE:
        torch.save(netF.state_dict(), osp.join(cfg.output_dir, "target_F_" + cfg.savename + ".pt"))
        torch.save(netB.state_dict(), osp.join(cfg.output_dir, "target_B_" + cfg.savename + ".pt"))
        torch.save(netC.state_dict(), osp.join(cfg.output_dir, "target_C_" + cfg.savename + ".pt"))
    
    return netF, netB, netC


def print_cfg(cfg):
    s = "==========================================\n"
    for arg, content in cfg.__dict__.items():
        s += "{}:{}\n".format(arg, content)
    return s

def get_distances(X, Y, dist_type="cosine"):
    if dist_type == "euclidean":
        distances = torch.cdist(X, Y)
    elif dist_type == "cosine":
        distances = 1 - torch.matmul(F.normalize(X, dim=1), F.normalize(Y, dim=1).T)
    else:
        raise NotImplementedError(f"{dist_type} distance not implemented.")

    return distances

def obtain_nearest(loader, netF, netB, netC, clip_model):
    start_test = True
    top_k = 3
    num_sample=len(loader.dataset)
    confidence = [0 for _ in range(num_sample)]
    confidence_clip = [0 for _ in range(num_sample)]
    nearest_data = [ 0 for _ in range(num_sample)]
    nearest_clip = [ 0 for _ in range(num_sample)]
    topk_idx = [0 for _ in range(num_sample)]
    topk_clip = [0 for _ in range(num_sample)]
    nearest_graph = [0 for _ in range(num_sample)]

    with torch.no_grad():
        iter_test = iter(loader)
        for _ in range(len(loader)):
            data = next(iter_test)
            inputs, inputs_clip = data[0]
            labels = data[1]
            idx = data[-1]
            inputs = inputs.cuda()
            inputs_clip = inputs_clip.cuda()
            feas = netB(netF(inputs))
            outputs = netC(feas)
            outputs_clip = clip_model(inputs_clip)[0]

            if start_test:
                all_feature = feas.float().cpu()
                all_output = outputs.float().cpu()
                all_idx = idx.int().cpu()
                all_output_clip = outputs_clip.float().cpu()
                start_test = False
            else:
                all_feature = torch.cat((all_feature, feas.float().cpu()), 0)
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_idx = torch.cat((all_idx, idx.int().cpu()), 0)
                all_output_clip = torch.cat((all_output_clip, outputs_clip.float().cpu()), 0)

    all_output = nn.Softmax(dim=1)(all_output)
    all_output_clip = nn.Softmax(dim=1)(all_output_clip)

    start = 0
    for i, feat in enumerate(all_feature.split(64)):
        batch = feat.shape[0]
        tar_idxs = all_idx[start:start+batch]
        out_clip = all_output_clip[start:start+batch]
        out = all_output[start:start+batch]
        conf = torch.max(out,dim=1)[0]
        conf_clip = torch.max(out_clip, dim=1)[0]
        distances = get_distances(feat, all_feature)
        distances_clip = get_distances(out_clip, all_output_clip, 'cosine')
        _, idxs = distances.sort()
        _, indexs = distances_clip.sort()
        idxs = idxs[:, 1:top_k+1]
        idxs = idxs.flatten().tolist()
        indexs = indexs[:, 1:top_k+1]
        indexs = indexs.flatten().tolist()
        tar_index = all_idx[idxs].reshape(batch,-1)
        clip_index = all_idx[indexs].reshape(batch,-1)
        for i,tar_idx in enumerate(tar_idxs):
            nearest_data[tar_idx] = out[i].unsqueeze(0)
            nearest_clip[tar_idx] = out_clip[i].unsqueeze(0)
            topk_idx[tar_idx] = tar_index[i].unsqueeze(0)
            topk_clip[tar_idx] = clip_index[i].unsqueeze(0)
            confidence[tar_idx] = conf[i].unsqueeze(0)
            confidence_clip[tar_idx] = conf_clip[i].unsqueeze(0)
        start += batch
    
    nearest_data = torch.cat(nearest_data,0)
    nearest_clip = torch.cat(nearest_clip,0)
    topk_idx = torch.cat(topk_idx,0)
    topk_clip = torch.cat(topk_clip,0)
    confidence = torch.cat(confidence,0)
    confidence_clip = torch.cat(confidence_clip, 0)

    return confidence, confidence_clip, nearest_data, nearest_clip, topk_idx, topk_clip


def clip_pre_text(cfg):
    List_rd = []
    with open(cfg.name_file) as f:
        for line in f:
            List_rd.extend([i for i in line.split()])
    f.close()
    classnames = List_rd
    classnames = [name.replace("_", " ") for name in classnames]
    cfg.classname = classnames
    prompt_prefix = cfg.DIFO.CTX_INIT.replace("_", " ")
    prompts = [prompt_prefix + " " + name + "." for name in classnames]
    tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).cuda()
    return tokenized_prompts


def clip_text(model, text_features, inputs_test):
    image_features = model.encode_image(inputs_test)

    logit_scale = model.logit_scale.data
    logit_scale = logit_scale.exp().cpu()
    image_features = image_features / image_features.norm(dim=1, keepdim=True)
    logits = logit_scale * image_features @ text_features.t()
    return logits

def normalize_(logit):
    mean = logit.mean(dim=-1, keepdims=True)
    stdv = logit.std(dim=-1, keepdims=True)
    return (logit - mean) / (1e-7 + stdv)

def target2onehot(targets, n_classes):
    onehot = torch.zeros(targets.shape[0], n_classes).to(targets.device)
    onehot.scatter_(dim=1, index=targets.long().view(-1, 1), value=1.0)
    return onehot

def optimise_ridge_parameter(Features, Y):
    ridges = 10.0 ** np.arange(-8, 9)
    num_val_samples = int(Features.shape[0] * 0.8)
    losses = []
    Q_val = Features[0:num_val_samples, :].T @ Y[0:num_val_samples, :]
    G_val = Features[0:num_val_samples, :].T @ Features[0:num_val_samples, :]
    for ridge in ridges:
        Wo = torch.linalg.solve(G_val + ridge * torch.eye(G_val.size(dim=0)),
                                Q_val).T 
        Y_train_pred = Features[num_val_samples::, :] @ Wo.T
        losses.append(F.mse_loss(Y_train_pred, Y[num_val_samples::, :]))
    ridge = ridges[np.argmin(np.array(losses))]
    print('selected lambda =', ridge)
    return ridge
