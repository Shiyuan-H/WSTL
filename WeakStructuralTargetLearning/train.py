import os
import sys
from tqdm import tqdm
from tensorboardX import SummaryWriter
import argparse
import logging
import time
import random
import numpy as np
import torch
import torch.optim as optim
from torchvision import transforms
import torch.backends.cudnn as cudnn
from wstl import inference as test_utils
from torch.utils.data import DataLoader
from wstl.model import VNet
from wstl import losses
from wstl.augmentation import FullAugmentor
from wstl.data import Dataloader, RandomCrop, RandomRotFlip, ToTensor, TwoStreamBatchSampler
from skimage.measure import label
from wstl.targets import rule_loss_fn

parser = argparse.ArgumentParser(description='Train the hard-label WSTL method')
parser.add_argument('--dataset', type=str, default='Pancreas', choices=['LA', 'Pancreas', 'brats19'], help='dataset name')
parser.add_argument('--model', type=str, default="WSTL", help='checkpoint name prefix')
parser.add_argument('--self_iterations', type=int, default=1000, help='maximum epoch number to train')
parser.add_argument('--max_iterations', type=int, default=14000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size per gpu')
parser.add_argument('--labeled_bs', type=int, default=2, help='labeled_batch_size per gpu')
parser.add_argument('--base_lr', type=float, default=0.01, help='maximum epoch number to train')
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--gpu', type=str, default='0', help='GPU to use')
parser.add_argument('--labeled_idxs', type=int, default=12, help='labeled_numbers')
parser.add_argument('--total_idxs', type=int, default=62, help='total_sample_numbers')
parser.add_argument('--data-root', type=str, default=None, help='Dataset folder containing the ordered lists and HDF5 files')
parser.add_argument('--output-dir', type=str, default=None, help='Directory for checkpoints and logs')

args = parser.parse_args()

data_root = args.data_root or os.path.join("..", "dataset", args.dataset, "Flods")
snapshot_path = (args.output_dir or os.path.join("runs", "{}_{}_{}_seed{}".format(args.dataset, args.model, args.labeled_idxs, args.seed))).rstrip("/") + "/"

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
batch_size = args.batch_size * len(args.gpu.split(','))
self_iterations = args.self_iterations
max_iterations = args.max_iterations
base_lr = args.base_lr
labeled_bs = args.labeled_bs

if args.deterministic:
    cudnn.benchmark = False
    cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

num_classes = 2
if args.dataset == "LA":
    patch_size = (112, 112, 80)
elif args.dataset == "Pancreas":
    patch_size = (96, 96, 96)
elif args.dataset == 'brats19':
    patch_size = (96, 96, 96)

def get_cut_mask(prob, nms=0):
    conf, masks = prob.max(dim=1)
    if nms == 1:
        masks = LargestCC_pancreas(masks)
    return conf, masks


def LargestCC_pancreas(segmentation):
    N = segmentation.shape[0]
    batch_list = []
    for n in range(N):
        n_prob = segmentation[n].detach().cpu().numpy()
        labels = label(n_prob)
        if labels.max() != 0:
            largestCC = labels == np.argmax(np.bincount(labels.flat)[1:]) + 1
        else:
            largestCC = n_prob
        batch_list.append(largestCC)

    return torch.Tensor(np.array(batch_list)).cuda()

@torch.no_grad()
def update_ema_variables(model, ema_model, alpha):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)

def worker_init_fn(worker_id):
    random.seed(args.seed + worker_id)

def load_net(net, path):
    state = torch.load(str(path))
    net.load_state_dict(state)


if __name__ == "__main__":
    ## make logger file
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)

    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    model_t = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=True).cuda()

    if args.dataset == "LA":
        db_train = Dataloader(base_dir=data_root, dataset_name='LA',
                              split='train',
                              train_flod='train.list',
                              transform=transforms.Compose([
                                  RandomCrop(patch_size),
                                  ToTensor(),
                              ]))
    elif args.dataset == "Pancreas":
        db_train = Dataloader(base_dir=data_root, dataset_name='Pancreas',
                              split='train',
                              train_flod='train.list',
                              transform=transforms.Compose([
                                  RandomCrop(patch_size),
                                  ToTensor(),
                              ]))
    elif args.dataset == "brats19":
        db_train = Dataloader(base_dir=data_root, dataset_name='brats19',
                              split='train',
                              train_flod='train.list',
                              transform=transforms.Compose([
                                  RandomRotFlip(),
                                  RandomCrop(patch_size),
                                  ToTensor(),
                              ]))

    labeled_idxs = list(range(args.labeled_idxs))
    unlabeled_idxs = list(range(args.labeled_idxs, args.total_idxs))

    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, batch_size, batch_size - labeled_bs)
    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    t_optimizer = optim.SGD(model_t.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)

    writer = SummaryWriter(snapshot_path + 'log')
    logging.info("{} itertations per epoch".format(len(trainloader)))
    self_epoch = self_iterations // len(trainloader) + 1
    # Retain training mode for the EMA teacher, including BatchNorm statistics.
    model_t.train()
    iter_num = 0

    for epoch_num in tqdm(range(self_epoch), ncols=70, disable=True):
        time1 = time.time()
        for i_batch, sampled_batch in enumerate(trainloader):
            time2 = time.time()
            volume_batch, volume_label = sampled_batch['image'], sampled_batch['label']
            volume_batch, volume_label = volume_batch.cuda(), volume_label.cuda()

            labeled_img = volume_batch[:labeled_bs]
            GT = volume_label[:labeled_bs]

            out = model_t(labeled_img, return_rule_out=True)

            logits_t, region_pred_t, region_shape_logits = out
            prob_t = torch.softmax(logits_t, dim=1)
            loss_seg = losses.dice_loss(prob_t[:, 1, ...], (GT == 1))
            loss_rule = rule_loss_fn(region_ratio_pred=region_pred_t, region_shape_logits=region_shape_logits, GT=GT)
            loss = loss_seg/loss_seg.detach() + loss_rule/loss_rule.detach()

            t_optimizer.zero_grad()
            loss.backward()
            t_optimizer.step()

            iter_num += 1
            if iter_num >= self_iterations:
                break

    save_best_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
    torch.save(model_t.state_dict(), save_best_path)
    logging.info("save best model to {}".format(save_best_path))

    model_s = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=True).cuda()
    load_net(model_s, save_best_path)
    for param in model_t.parameters():
            param.detach_()   # ema_model set
            param.requires_grad = False
            
    s_optimizer = optim.SGD(model_s.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4)
    iter_num = 0
    best_dice = 0
    max_epoch = max_iterations // len(trainloader) + 1
    model_s.train()
    strong_perturbation = FullAugmentor()

    for epoch_num in tqdm(range(max_epoch), ncols=70, disable=True):
        for i_batch, sampled_batch in enumerate(trainloader):
            volume_batch, volume_label = sampled_batch['image'], sampled_batch['label']
            volume_batch, volume_label = volume_batch.cuda(), volume_label.cuda()

            labeled_img   = volume_batch[:labeled_bs]
            GT            = volume_label[:labeled_bs]         # (B_l,D,H,W) or (B_l,1,D,H,W)
            unlabeled_img = volume_batch[labeled_bs:]

            with torch.no_grad():
                logits_t = model_t(unlabeled_img)
                prob_t = torch.softmax(logits_t, dim=1)
                conf, pseudo = get_cut_mask(prob_t, nms=1)
                conf_map = torch.clamp(2 * (conf - 0.5), min=0.0, max=1.0)
                label_in = torch.cat([GT, pseudo])

                aug_img = strong_perturbation.forward_image(unlabeled_img)
                input_img = torch.cat([labeled_img, aug_img], dim=0)

            # student forward
            out = model_s(input_img, return_rule_out=True)
            logits_s, region_pred_s, region_shape_logits = out
            prob_s = torch.softmax(logits_s, dim=1)

            # loss
            loss_sup = losses.dice_loss(prob_s[:labeled_bs, 1, ...], (GT == 1))
            loss_unsup = losses.dice_mask_loss(prob_s[labeled_bs:, 1, ...], (pseudo == 1), conf_map)
            loss_seg = loss_sup + loss_unsup
            loss_rule = rule_loss_fn(region_ratio_pred=region_pred_s, region_shape_logits=region_shape_logits, GT=label_in)
            loss = loss_seg/loss_seg.detach() + loss_rule/loss_rule.detach()

            s_optimizer.zero_grad()
            loss.backward()
            s_optimizer.step()
            update_ema_variables(model_s, model_t, 0.99)

            if iter_num % 200 == 0 and iter_num >= 1000:
                model_s.eval()
                if args.dataset == "LA":
                    dice_sample = test_utils.var_all_case(model_s, num_classes=num_classes, patch_size=patch_size, stride_xy=18, stride_z=4, dataset_name='LA', data_root=data_root)
                elif args.dataset == "Pancreas":
                    dice_sample = test_utils.var_all_case(model_s, num_classes=num_classes, patch_size=patch_size, stride_xy=16, stride_z=16, dataset_name='Pancreas', data_root=data_root)
                elif args.dataset == "brats19":
                    dice_sample = test_utils.var_all_case(model_s, num_classes=num_classes, patch_size=patch_size, stride_xy=64, stride_z=64, dataset_name='brats19', data_root=data_root)

                if dice_sample > best_dice:
                    best_dice = dice_sample
                    save_best_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
                    torch.save(model_s.state_dict(), save_best_path)
                    logging.info("save best model {} to {}".format(iter_num, save_best_path))
                writer.add_scalar('Var_dice/Dice', dice_sample, iter_num)
                model_s.train()

            if iter_num >= max_iterations:
                break
            time1 = time.time()
            iter_num = iter_num + 1

    writer.close()
