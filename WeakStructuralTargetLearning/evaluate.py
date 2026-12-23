import argparse
import os
import numpy as np
import torch
from wstl.model import VNet
from wstl.inference import case_paths, test_all_case


def main():
    parser = argparse.ArgumentParser(description='Evaluate the hard-label WSTL model')
    parser.add_argument('--dataset', choices=['LA', 'Pancreas', 'brats19'], required=True)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--dataset_order', default='0', help='LA/Pancreas final test list suffix')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    root = args.data_root or os.path.join('..', 'dataset', args.dataset, 'Flods')
    list_name = 'test.list' if args.dataset == 'brats19' else 'test' + args.dataset_order + '.list'
    image_list = case_paths(root, args.dataset, list_name)
    if args.dataset == 'LA':
        patch_size, stride_xy, stride_z = (112, 112, 80), 18, 4
    elif args.dataset == 'Pancreas':
        patch_size, stride_xy, stride_z = (96, 96, 96), 16, 16
    else:
        patch_size, stride_xy, stride_z = (96, 96, 96), 64, 64

    net = VNet(n_channels=1, n_classes=2, normalization='batchnorm', has_dropout=False)
    model = net.cuda()
    net.load_state_dict(torch.load(args.checkpoint))
    print('init weight from {}'.format(args.checkpoint))
    net.eval()
    avg_metric = test_all_case(model, image_list, num_classes=2,
                              patch_size=patch_size, stride_xy=stride_xy, stride_z=stride_z)
    output_dir = args.output_dir or os.path.join(os.path.dirname(args.checkpoint), 'evaluation')
    os.makedirs(output_dir, exist_ok=True)
    np.savetxt(os.path.join(output_dir, args.dataset_order + '.txt'), avg_metric, fmt='%.8f')
    print('Dice, Jaccard, HD95, ASD:', avg_metric)


if __name__ == '__main__':
    main()
