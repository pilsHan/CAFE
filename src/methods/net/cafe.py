import os.path as osp
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from src.utils import loss, prompt_tuning, IID_losses
from src.models import network, shot_model
from sklearn.metrics import confusion_matrix
import clip
from src.utils.utils import *
from src.data.datasets.data_loading import get_test_loader
from src.data.datasets.imagenet_subsets import IMAGENET_A_MASK, IMAGENET_R_MASK, IMAGENET_V_MASK
from src.models.model import *
from data.imagnet_prompts import imagenet_classes
from clip.custom_clip import get_custom_clip


def lr_scheduler(optimizer, iter_num, max_iter, gamma=10, power=0.75):
    decay = (1 + gamma * iter_num / max_iter) ** (-power)
    for param_group in optimizer.param_groups:
        param_group['lr'] = param_group['lr0'] * decay
        param_group['weight_decay'] = 1e-3
        param_group['momentum'] = 0.9
        param_group['nesterov'] = True
    return optimizer


def cal_acc(loader, base_model, flag=False):
    start_test = True
    with torch.no_grad():
        iter_test = iter(loader)
        for i in range(len(loader)):
            data = next(iter_test)
            inputs = data[0]
            labels = data[1]
            inputs = inputs.cuda()
            outputs = base_model(inputs)
            if start_test:
                all_output = outputs.float().cpu()
                all_label = labels.float()
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_label = torch.cat((all_label, labels.float()), 0)
    _, predict = torch.max(all_output, 1)
    accuracy = torch.sum(torch.squeeze(predict).float() == all_label).item() / float(all_label.size()[0])
    mean_ent = torch.mean(loss.Entropy(nn.Softmax(dim=1)(all_output))).cpu().data.item()

    if flag:
        matrix = confusion_matrix(all_label, torch.squeeze(predict).float())
        acc = matrix.diagonal() / matrix.sum(axis=1) * 100
        aacc = acc.mean()
        aa = [str(np.round(i, 2)) for i in acc]
        acc = ' '.join(aa)
        return aacc, acc
    else:
        return accuracy * 100, mean_ent

def cal_acc_clip(loader, base_model, flag=False):
    start_test = True
    with torch.no_grad():
        iter_test = iter(loader)
        for i in range(len(loader)):
            data = next(iter_test)
            inputs = data[0]
            labels = data[1]
            inputs = inputs.cuda()
            outputs, _, _, _ = base_model(inputs)
            if start_test:
                all_output = outputs.float().cpu()
                all_label = labels.float()
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_label = torch.cat((all_label, labels.float()), 0)
    _, predict = torch.max(all_output, 1)
    accuracy = torch.sum(torch.squeeze(predict).float() == all_label).item() / float(all_label.size()[0])
    mean_ent = torch.mean(loss.Entropy(nn.Softmax(dim=1)(all_output))).cpu().data.item()

    if flag:
        matrix = confusion_matrix(all_label, torch.squeeze(predict).float())
        acc = matrix.diagonal() / matrix.sum(axis=1) * 100
        aacc = acc.mean()
        aa = [str(np.round(i, 2)) for i in acc]
        acc = ' '.join(aa)
        return aacc, acc
    else:
        return accuracy * 100, mean_ent


def op_copy(optimizer):
    for param_group in optimizer.param_groups:
        param_group['lr0'] = param_group['lr']
    return optimizer


def train_target(cfg):
    clip_model = get_custom_clip(cfg, cfg.CAFE.ARCH, int(cfg.GPU_ID), cfg.CAFE.N_CTX, cfg.CAFE.CTX_INIT)
    text_inputs = clip_pre_text(cfg)
    clip_model.eval()
    if 'image' in cfg.SETTING.DATASET:
        if cfg.MODEL.ARCH[0:3] == 'res':
            netF = network.ResBase(res_name=cfg.MODEL.ARCH)
        elif cfg.MODEL.ARCH[0:3] == 'vgg':
            netF = network.VGGBase(vgg_name=cfg.MODEL.ARCH)
        netC = network.Net2(2048, 1000)
        netC_src = network.cosine_classifier(1000, 2048)
        base_model = get_model(cfg, cfg.class_num)
        netC.linear.load_state_dict(base_model.model.fc.state_dict())
        del base_model
        del base_model2
        Shot_model = shot_model.OfficeHome_Shot(netF, netC)
        Shot_model2 = shot_model.OfficeHome_Shot(netF_src, netC_src)
        base_model = Shot_model
        base_model2 = Shot_model2

        if cfg.SETTING.DATASET == "imagenet_a":
            base_model = ImageNetXWrapper(base_model, IMAGENET_A_MASK)
            base_model2 = ImageNetXWrapper(base_model2, IMAGENET_A_MASK)
        elif cfg.SETTING.DATASET == "imagenet_r":
            base_model = ImageNetXWrapper(base_model, IMAGENET_R_MASK)
            base_model2 = ImageNetXWrapper(base_model2, IMAGENET_R_MASK)
        elif cfg.SETTING.DATASET == "imagenet_d109":
            base_model = ImageNetXWrapper(base_model, IMAGENET_D109_MASK)
            base_model2 = ImageNetXWrapper(base_model2, IMAGENET_D109_MASK)
        elif cfg.SETTING.DATASET == "imagenet_v":
            base_model = ImageNetXWrapper(base_model, IMAGENET_V_MASK)
            base_model2 = ImageNetXWrapper(base_model2, IMAGENET_V_MASK)
    else:
        base_model = get_model(cfg, cfg.class_num)
        base_model2 = get_model2(cfg, cfg.class_num)
    base_model = base_model.cuda()
    base_model2 = base_model2.cuda()
    
    param_group = []
    for k, v in base_model.named_parameters():
        if 'netC' in k or 'fc' in k:
            v.requires_grad = False
        else:
            param_group += [{'params': v, 'lr': cfg.OPTIM.LR}]
    

    for k, v in clip_model.named_parameters():
        v.requires_grad = False

    for k, v in clip_model.prompt_learner.named_parameters():
        if "ctx" in k:
            v.requires_grad = True
            param_group += [{'params': v, 'lr': cfg.OPTIM.LR}]
        else:
            v.requires_grad = False
            
    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)

    cfg.ADAPTATION = 'tent'
    domain_name = cfg.domain[cfg.SETTING.T]
    source_domain_name = cfg.domain[cfg.SETTING.S]
    target_data_loader = get_test_loader(adaptation=cfg.ADAPTATION,
                                         dataset_name=cfg.SETTING.DATASET,
                                         root_dir=cfg.DATA_DIR,
                                         domain_name=domain_name,
                                         rng_seed=cfg.SETTING.SEED,
                                         batch_size=cfg.TEST.BATCH_SIZE,
                                         shuffle=True,
                                         workers=cfg.NUM_WORKERS)

    test_data_loader = get_test_loader(adaptation=cfg.ADAPTATION,
                                       dataset_name=cfg.SETTING.DATASET,
                                       root_dir=cfg.DATA_DIR,
                                       domain_name=domain_name,
                                       rng_seed=cfg.SETTING.SEED,
                                       batch_size=cfg.TEST.BATCH_SIZE * 3,
                                       shuffle=False,
                                       workers=cfg.NUM_WORKERS)

    source_test_data_loader = get_test_loader(adaptation=cfg.ADAPTATION,
                                       dataset_name=cfg.SETTING.DATASET,
                                       root_dir=cfg.DATA_DIR,
                                       domain_name=source_domain_name,
                                       rng_seed=cfg.SETTING.SEED,
                                       batch_size=cfg.TEST.BATCH_SIZE * 3,
                                       shuffle=False,
                                       workers=cfg.NUM_WORKERS)

    max_iter = cfg.TEST.MAX_EPOCH * len(target_data_loader)
    interval_iter = max_iter // cfg.TEST.INTERVAL
    iter_num = 0
    text_features = None

    base_model.eval()
    with torch.no_grad():
        confidence, confidence_clip, _, _, _, _ = obtain_nearest(target_data_loader, base_model, clip_model)

    num_sample = len(target_data_loader.dataset)
    print("num_sample : ", num_sample)
    score_bank = torch.randn(num_sample, 256).cuda()
    clip_bank2 = torch.randn(num_sample)

    with torch.no_grad():
        iter_test = iter(target_data_loader)
        for i in range(len(target_data_loader)):
            data = next(iter_test)
            inputs = data[0]
            indx = data[-1]
            inputs = inputs.cuda()
            features = base_model.encoder(inputs)
            outputs = base_model.fc(features)
            score_bank[indx] = features.detach().clone()
            outputs = nn.Softmax(dim=1)(outputs)
            logits_zs, features, _, _ = clip_model(inputs)
            clip_bank2[indx] =  torch.max(confidence_clip[indx].reshape(-1,1).cuda() * F.softmax(logits_zs,1) + confidence[indx].reshape(-1,1).cuda() * outputs,dim=1)[1].cpu().float()

    if 'image' in cfg.SETTING.DATASET:
        M = 1000
        base_model2.netC.weight = nn.Parameter(
            torch.Tensor(256, M).cuda())
        base_model2.netC.RP_dim = M
        W_rand = torch.randn(256, M).cuda()
        base_model2.netC.W_rand = W_rand
        Q = torch.zeros(M, cfg.class_num)
        G = torch.zeros(M, M)
        Y = target2onehot(clip_bank2, cfg.class_num)
        Features_h = F.relu(score_bank.cpu() @ W_rand.cpu())
        Q = Q + Features_h.T @ Y
        G = G + Features_h.T @ Features_h
        ridge = 1000
        Wo = torch.linalg.solve(G + ridge * torch.eye(G.size(dim=0)), Q).T
        base_model2.netC.weight.data = Wo[0: base_model2.netC.weight.data.shape[0], :].cuda()
    else:
        M = 1000
        base_model2.fc.weight = nn.Parameter(
            torch.Tensor(256, M).cuda())
        base_model2.fc.RP_dim = M
        W_rand = torch.randn(256, M).cuda()
        base_model2.fc.W_rand = W_rand
        Q = torch.zeros(M, cfg.class_num)
        G = torch.zeros(M, M)
        Y = target2onehot(clip_bank2, cfg.class_num)
        Features_h = F.relu(score_bank.cpu() @ W_rand.cpu())
        Q = Q + Features_h.T @ Y
        G = G + Features_h.T @ Features_h
        ridge = 1000
        Wo = torch.linalg.solve(G + ridge * torch.eye(G.size(dim=0)), Q).T
        base_model2.fc.weight.data = Wo[0: base_model2.fc.weight.data.shape[0], :].cuda()
    
    acc_s_te, _ = cal_acc(test_data_loader, base_model, False)
    log_str = 'Task: {}, Iter:{}/{}; Accuracy = {:.2f}%'.format(cfg.name, iter_num, max_iter, acc_s_te)
    acc_s_te1, _ = cal_acc(test_data_loader, base_model2, False)
    log_str1 = 'CLF, Iter:{}/{}; Accuracy = {:.2f}%'.format(iter_num, max_iter, acc_s_te1)
    acc_s_te2, _ = cal_acc_clip(test_data_loader, clip_model, False)
    log_str2 = 'CLIP, Iter:{}/{}; Accuracy = {:.2f}%'.format(iter_num, max_iter, acc_s_te2)
    
    logger.info(log_str)
    logger.info(log_str1)
    logger.info(log_str2)
    
    base_model.train()
    while iter_num < max_iter:
        try:
            inputs_test, _, tar_idx = next(iter_test)
        except:
            iter_test = iter(target_data_loader)
            inputs_test, _, tar_idx = next(iter_test)
        if inputs_test.size(0) == 1:
            continue

        iter_num += 1
        lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

        inputs_test = inputs_test.cuda()
        features_test = base_model.encoder(inputs_test)
        outputs_test = base_model.fc(features_test)
        outputs_test2 = base_model2.fc(base_model2.encoder(inputs_test).detach())
        softmax_out = nn.Softmax(dim=1)(outputs_test)
        
        logits_fast, features, logits_zs, _ = clip_model(inputs_test)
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
        gentropy_loss = torch.sum(-msoftmax * torch.log(msoftmax + cfg.CAFE.EPSILON))
        classifier_loss -= delta * gentropy_loss
        msoftmax = softmax_out.mean(dim=0)
        gentropy_loss = torch.sum(-msoftmax * torch.log(msoftmax + cfg.CAFE.EPSILON))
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

        optimizer.zero_grad()
        classifier_loss.backward()
        optimizer.step()
        
        if iter_num % interval_iter == 0:
            base_model.eval()
            clip_model.eval()
            with torch.no_grad():
                iter_test = iter(target_data_loader)
                for i in range(len(target_data_loader)):
                    data = next(iter_test)
                    inputs = data[0]
                    indx = data[-1]
                    inputs = inputs.cuda()
                    features = base_model.encoder(inputs)
                    outputs = base_model.fc(features)
                    outputs = nn.Softmax(dim=1)(outputs)
                    logits_fast, features, _, _ = clip_model(inputs)
                    clip_bank2[indx] = torch.max(nn.Softmax(dim=1)(logits_fast), dim=1)[1].cpu().float()

            Q = torch.zeros(M, cfg.class_num)
            Y = target2onehot(clip_bank2, cfg.class_num)
            Q = Q + Features_h.T @ Y
            Wo = torch.linalg.solve(G + ridge * torch.eye(G.size(dim=0)), Q).T
            base_model2.fc.weight.data = Wo[0: base_model2.fc.weight.data.shape[0], :].cuda()
            base_model.train()
            
        if iter_num % interval_iter == 0 or iter_num == max_iter:
            base_model.eval()
            base_model2.eval()
            clip_model.eval()
            if cfg.SETTING.DATASET == 'VISDA-C':
                acc_s_te, acc_list = cal_acc(test_data_loader, base_model, True)
                log_str = 'Task: {}, Iter:{}/{}; Accuracy = {:.2f}%;loss ={}'.format(cfg.name, iter_num, max_iter,
                                                                                     acc_s_te,
                                                                                     classifier_loss) + '\n' + acc_list
            else:
                acc_s_te, _ = cal_acc(test_data_loader, base_model, False)
                log_str = 'Task: {}, Iter:{}/{}; Accuracy = {:.2f}%;loss ={}'.format(cfg.name, iter_num, max_iter,acc_s_te, classifier_loss)
                acc_s_te1, _ = cal_acc(test_data_loader, base_model2, False)
                log_str1 = 'CLF, Iter:{}/{}; Accuracy = {:.2f}%'.format(iter_num, max_iter,acc_s_te1)
                acc_s_te2, _ = cal_acc_clip(test_data_loader, clip_model, False)
                log_str2 = 'CLIP, Iter:{}/{}; Accuracy = {:.2f}%'.format(iter_num, max_iter,acc_s_te2)
                acc_s_te3, _ = cal_acc(source_test_data_loader, base_model, False)
                log_str3 = 'Source, Iter:{}/{}; Accuracy = {:.2f}%'.format(iter_num, max_iter, acc_s_te3)

            logger.info(log_str)
            logger.info(log_str1)
            logger.info(log_str2)
            logger.info(log_str3)
            base_model.train()

    if cfg.ISSAVE:
        torch.save(base_model.state_dict(), osp.join(cfg.output_dir, "target" + cfg.savename + ".pt"))

    return base_model


def get_distances(X, Y, dist_type="cosine"):
    if dist_type == "euclidean":
        distances = torch.cdist(X, Y)
    elif dist_type == "cosine":
        distances = 1 - torch.matmul(F.normalize(X, dim=1), F.normalize(Y, dim=1).T)
    else:
        raise NotImplementedError(f"{dist_type} distance not implemented.")

    return distances


def obtain_nearest(loader, base_model, clip_model):
    start_test = True
    top_k = 5
    num_sample = len(loader.dataset)
    confidence = [0 for _ in range(num_sample)]
    confidence_clip = [0 for _ in range(num_sample)]
    nearest_data = [0 for _ in range(num_sample)]
    nearest_clip = [0 for _ in range(num_sample)]
    topk_idx = [0 for _ in range(num_sample)]
    topk_clip = [0 for _ in range(num_sample)]
    with torch.no_grad():
        iter_test = iter(loader)
        for _ in range(len(loader)):
            data = next(iter_test)
            inputs = data[0]
            labels = data[1]
            idx = data[-1]
            inputs = inputs.cuda()
            outputs = base_model(inputs)
            outputs_clip = clip_model(inputs)[0]

            if start_test:
                all_output = outputs.float().cpu()
                all_idx = idx.int().cpu()
                all_output_clip = outputs_clip.float().cpu()
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_idx = torch.cat((all_idx, idx.int().cpu()), 0)
                all_output_clip = torch.cat((all_output_clip, outputs_clip.float().cpu()), 0)

    all_output = nn.Softmax(dim=1)(all_output)
    all_output_clip = nn.Softmax(dim=1)(all_output_clip)

    start = 0
    for i, prob in enumerate(all_output.split(64)):
        batch = prob.shape[0]
        tar_idxs = all_idx[start:start + batch]
        out_clip = all_output_clip[start:start + batch]
        out = all_output[start:start + batch]
        conf = torch.max(out,dim=1)[0]
        conf_clip = torch.max(out_clip, dim=1)[0]
        distances = get_distances(prob, all_output)
        distances_clip = get_distances(out_clip, all_output_clip, 'cosine')
        _, idxs = distances.sort()
        _, indexs = distances_clip.sort()
        idxs = idxs[:, 1:top_k + 1]
        idxs = idxs.flatten().tolist()
        indexs = indexs[:, 1:top_k + 1]
        indexs = indexs.flatten().tolist()
        tar_index = all_idx[idxs].reshape(batch, -1)
        clip_index = all_idx[indexs].reshape(batch, -1)
        for i, tar_idx in enumerate(tar_idxs):
            nearest_data[tar_idx] = out[i].unsqueeze(0)
            nearest_clip[tar_idx] = out_clip[i].unsqueeze(0)
            topk_idx[tar_idx] = tar_index[i].unsqueeze(0)
            topk_clip[tar_idx] = clip_index[i].unsqueeze(0)
            confidence[tar_idx] = conf[i].unsqueeze(0)
            confidence_clip[tar_idx] = conf_clip[i].unsqueeze(0)
        start += batch

    nearest_data = torch.cat(nearest_data, 0)
    nearest_clip = torch.cat(nearest_clip, 0)
    topk_idx = torch.cat(topk_idx, 0)
    topk_clip = torch.cat(topk_clip, 0)
    confidence = torch.cat(confidence, 0)
    confidence_clip = torch.cat(confidence_clip, 0)
    return confidence, confidence_clip, nearest_data, nearest_clip, topk_idx, topk_clip


def clip_pre_text(cfg):
    List_rd = []
    if 'image' in cfg.SETTING.DATASET:
        classnames_all = imagenet_classes
        classnames = []
        if cfg.SETTING.DATASET.split('_')[-1] in ['a', 'r', 'v']:
            label_mask = eval("imagenet_{}_mask".format(cfg.SETTING.DATASET.split('_')[-1]))
            if 'r' in cfg.SETTING.DATASET:
                for i, m in enumerate(label_mask):
                    if m:
                        classnames.append(classnames_all[i])
            else:
                classnames = [classnames_all[i] for i in label_mask]
        else:
            classnames = classnames_all
    else:
        with open(cfg.name_file) as f:
            for line in f:
                List_rd.extend([i for i in line.split()])
        f.close()
        classnames = List_rd
    classnames = [name.replace("_", " ") for name in classnames]
    cfg.classname = classnames
    prompt_prefix = cfg.LCFD.CTX_INIT.replace("_", " ")
    prompts = [prompt_prefix + " " + name + "." for name in classnames]
    tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).cuda()
    return tokenized_prompts

def normalize(logit):
    mean = logit.mean(dim=-1, keepdims=True)
    stdv = logit.std(dim=-1, keepdims=True)
    return (logit - mean) / (1e-7 + stdv)

def clip_text(model, text_features, inputs_test):
    with torch.no_grad():
        image_features = model.encode_image(inputs_test)
    logit_scale = model.logit_scale.data
    logit_scale = logit_scale.exp().cpu()
    image_features = image_features / image_features.norm(dim=1, keepdim=True)
    logits = logit_scale * image_features @ text_features.t()
    return logits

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
