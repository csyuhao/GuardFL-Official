import os
import json

import numpy as np
from numpy import dot
from numpy.linalg import norm
import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd import Variable
from torchvision import transforms
import random
import csv
import logging
from sklearn import preprocessing

from datasets.tiny_image import ImageFolderTruncated
from datasets.utils import load_cifar10_data, load_emnist_data, load_mnist_data, load_bin_mnist_data, load_sentiment140_data, load_reddit_data

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)
min_max_scaler = preprocessing.MinMaxScaler()


def min_max_scale(data_r):
    data_r = np.asarray(data_r)
    v = data_r[:].reshape((-1, 1))
    v_scaled = min_max_scaler.fit_transform(v)
    data_r = v_scaled
    return data_r


class AddGaussianNoise(object):
    def __init__(self, mean=0., std=1.):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)


def record_net_data_stats(y_train, net_dataidx_map, dataset):
    net_cls_counts = {}
    for net_i, dataidx in net_dataidx_map.items():
        unq, unq_cnt = np.unique(y_train[dataidx], return_counts=True)
        tmp = {unq[i]: unq_cnt[i] for i in range(len(unq))}
        net_cls_counts[net_i] = tmp
    logging.debug('Data statistics: %s' % str(net_cls_counts))

    if dataset == 'reddit':
        fields = ['id', 0] + [i for i in range(1, 50000)]
    elif dataset == 'sentiment140':
        fields = ['id', 0, 1]
    else:
        fields = ['id', 0] + [i for i in range(1, 10)]

    w = csv.DictWriter(open('client_data_distribution.csv', 'w'), fields)
    for key, val in sorted(net_cls_counts.items()):
        row = {'id': key}
        row.update(val)
        w.writerow(row)
    return net_cls_counts


def partition_data(dataset, datadir, partition, n_nets, alpha, args):

    n_train, y_train, idx_batch, net_dataidx_map = None, None, None, None

    if dataset == 'mnist':
        X_train, y_train, X_test, y_test = load_mnist_data(datadir)
        n_train = X_train.shape[0]
    elif dataset == 'bin-mnist':
        X_train, y_train, X_test, y_test = load_bin_mnist_data(datadir)
        n_train = X_train.shape[0]
    elif dataset == 'emnist':
        X_train, y_train, X_test, y_test = load_emnist_data(datadir)
        n_train = X_train.shape[0]
    elif dataset.lower() == 'cifar10':
        X_train, y_train, X_test, y_test = load_cifar10_data(datadir)
        n_train = X_train.shape[0]
    elif dataset == 'cinic10':
        _train_dir = './data/cinic10/cinic-10-trainlarge/train'
        cinic_mean = [0.47889522, 0.47227842, 0.43047404]
        cinic_std = [0.24205776, 0.23828046, 0.25874835]
        trainset = ImageFolderTruncated(_train_dir, transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: F.pad(Variable(x.unsqueeze(0), requires_grad=False), (4, 4, 4, 4), mode='reflect').data.squeeze()),
            transforms.ToPILImage(),
            transforms.RandomCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=cinic_mean, std=cinic_std),
        ]))
        y_train = trainset.get_train_labels
        n_train = y_train.shape[0]
    elif dataset == 'shakespeare':
        net_dataidx_map = {}
        with open(datadir[0]) as json_file:
            train_data = json.load(json_file)

        with open(datadir[1]) as json_file:
            test_data = json.load(json_file)

        for j in range(n_nets):
            client_user_name = train_data['users'][j]

            client_train_data = train_data['user_data'][client_user_name]['x']
            num_samples_train = len(client_train_data)
            net_dataidx_map[j] = [i for i in range(num_samples_train)]  # TODO: this is a dirty hack. needs modification
        return None, net_dataidx_map, None
    elif dataset == 'sentiment140':
        train_dir = '{}/sentiment-140'.format(datadir)
        X_train, y_train, X_test, y_test = load_sentiment140_data(train_dir, fraction_of_train=args.fraction_of_train)
        n_train = X_train.shape[0]
    elif dataset == 'reddit':
        train_dir = '{}/reddit'.format(datadir)
        X_train, y_train, X_test, y_test = load_reddit_data(train_dir)
        n_train = X_train.shape[0]

    if dataset == 'bin-mnist':
        labels = [0, 1]
        net_dataidx_map = {}
        idx_batch = [[] for _ in range(n_nets)]
        cnt = 0

        for label in labels:
            idx_k = np.where(y_train == label)[0]
            np.random.shuffle(idx_k)
            n_per_samples = int(idx_k.shape[0] // n_nets * len(labels))
            for i in range(n_nets // len(labels)):
                idx_batch[cnt] = idx_k[n_per_samples * i: n_per_samples * (i + 1)]
                cnt += 1

        for i in range(n_nets):
            net_dataidx_map[i] = idx_batch[i]
        return net_dataidx_map

    if partition == 'homo':
        idxs = np.random.permutation(n_train)
        batch_idxs = np.array_split(idxs, n_nets)
        net_dataidx_map = {i: batch_idxs[i] for i in range(n_nets)}
    elif partition == 'dirichlet':
        min_size = -1
        if dataset == 'sentiment140':
            labels = [0, 1]
        elif dataset == 'reddit':
            labels = list(set(y_train[:, 0].tolist()))
        else:
            labels = list(range(10))        # number of classes
        N = y_train.shape[0]
        net_dataidx_map = {}

        while min_size < 0:
            idx_batch = [[] for _ in range(n_nets)]
            # for each class in the dataset
            for label in labels:
                if dataset == 'reddit':
                    idx_k = np.where(y_train[:, 0] == label)[0]
                else:
                    idx_k = np.where(y_train == label)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(alpha, n_nets))
                # Balance
                proportions = np.array([p * (len(idx_j) < N / n_nets) for p, idx_j in zip(proportions, idx_batch)])
                proportions = proportions / proportions.sum()
                proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
                min_size = min([len(idx_j) for idx_j in idx_batch])

        # avoid 0 samples
        max_idx, max_samples = 0, 0
        for idx in range(n_nets):
            if len(idx_batch[idx]) > max_samples:
                max_samples = len(idx_batch[idx])
                max_idx = idx
        for idx, idx_j in enumerate(idx_batch):
            if len(idx_j) == 0:
                idx_batch[idx].append(idx_batch[max_idx][0])
                idx_batch[max_idx] = idx_batch[max_idx][1:]

        for j in range(n_nets):
            np.random.shuffle(idx_batch[j])
            net_dataidx_map[j] = idx_batch[j]

        if dataset == 'cifar10':
            if args.poison_type == 'howto' or args.poison_type == 'greencar-neo':
                green_car_indices = [874, 49163, 34287, 21422, 48003, 47001, 48030, 22984, 37533, 41336, 3678, 37365,
                                     19165, 34385, 41861, 39824, 561, 49588, 4528, 3378, 38658, 38735, 19500, 9744,
                                     47026, 1605, 389] + [32941, 36005, 40138]

                for k, v in net_dataidx_map.items():
                    remaining_indices = [i for i in v if i not in green_car_indices]
                    net_dataidx_map[k] = remaining_indices
    elif partition == 'cls-unbalance':

        def split_devices_into_groups(num_clients, num_labels):
            groups = []
            for i in range(num_clients):
                group_id = (i % num_labels) + 1
                groups.append(group_id)
            return groups

        def split_data_into_groups(data, num_labels, prob):
            groups = {i: [] for i in range(1, num_labels + 1)}

            for idx, cur_label in enumerate(data):
                if random.random() < prob:
                    group_id = (cur_label % num_labels) + 1
                else:
                    group_id = random.randint(1, num_labels)
                groups[group_id].append(idx)
            return groups

        if dataset == 'sentiment140':
            labels = [0, 1]
        elif dataset == 'reddit':
            labels = list(set(y_train[:, 0].tolist()))
        else:
            labels = list(range(10))  # number of classes
        net_dataidx_map = {}
        n_labels = len(labels)

        allocated_groups = split_devices_into_groups(n_nets, n_labels)
        data_groups = split_data_into_groups(y_train, n_labels, alpha)

        N = y_train.shape[0]
        avg_num_labels = int(N / n_nets)
        for i in range(n_nets):
            net_dataidx_map[i] = random.sample(data_groups[allocated_groups[i]], avg_num_labels)

    traindata_cls_counts = record_net_data_stats(y_train, net_dataidx_map, dataset)
    return net_dataidx_map


def seed_experiment(seed=0):
    import torch.backends.cudnn as cudnn
    # seed = 1234
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # TODO: Do we need deterministic in cudnn ? Double check
    cudnn.deterministic = True
    cudnn.benchmark = False
    logger.info('Seeded everything')


def calculate_sum_grad_diff(meta_data, num_cli=11, num_w=512, glob_update=None):
    v_x = [num_w * i for i in range(num_cli)]
    total_label = 10
    sum_diff_by_label = []
    glob_ret = []

    for data in meta_data:
        data = data.flatten()
        ret = []
        for i in range(total_label):
            temp_sum = np.sum(data[v_x[i]:v_x[i + 1]])
            ret.append(temp_sum)
        sum_diff_by_label.append(ret)
    if glob_update is not None:
        glob_update = glob_update.flatten()
        for i in range(total_label):
            glob_temp_sum = np.sum(glob_update[v_x[i]:v_x[i + 1]])
            glob_ret.append(glob_temp_sum)
    return np.asarray(sum_diff_by_label), np.asarray(glob_ret)


def get_distance_on_avg_net(weight_list, avg_weight, weight_update, total_cli=10):
    eucl_dis = []
    cs_dis = []
    for i in range(total_cli):
        # euclidean distance btw weight updates
        point = weight_update[i].flatten().reshape(-1, 1)
        base_p = avg_weight.flatten().reshape(-1, 1)
        ds = point - base_p
        sum_sq = np.dot(ds.T, ds)
        eucl_dis.append(float(np.sqrt(sum_sq).flatten()))
    for i in range(total_cli):
        # cosine similarity
        point = weight_list[i].flatten()
        base_p = avg_weight.flatten()
        cs = dot(point, base_p) / (norm(point) * norm(base_p))
        cs_dis.append(float(cs.flatten()))
    return eucl_dis, cs_dis


def get_cs_on_base_net(weight_update, avg_weight, total_cli=10):
    cs_list = []
    total_cli = len(weight_update)
    base_p = avg_weight.flatten()
    for i in range(total_cli):
        point = weight_update[i].flatten()
        cs = dot(point, base_p) / (norm(point) * norm(base_p))
        cs_list.append(float(cs.flatten()))
    return cs_list


def get_ed_on_base_net(weight_update, avg_weight, total_cli=10):
    ed_list = []
    total_cli = len(weight_update)
    for i in range(total_cli):
        point = weight_update[i].flatten().reshape(-1, 1)
        base_p = avg_weight.flatten().reshape(-1, 1)
        ds = point - base_p
        sum_sq = np.dot(ds.T, ds)
        ed_list.append(float(np.sqrt(sum_sq).flatten()))
    return ed_list


def dataset_info(dataset_name):

    if dataset_name == 'cifar10':
        return (3, 32, 32), 9
    elif dataset_name in ('mnist', 'emnist'):
        return (1, 28, 28), 7
    elif dataset_name == 'sentiment140':
        return (100, 50), 0
    elif dataset_name == 'reddit':
        return (50, 50), 42266
    elif dataset_name == 'bin-mnist':
        return (1, 28, 28), 1


def get_f3ba_config():
    mgda_normalize = None
    kernel_selection = 'movement'
    return mgda_normalize, kernel_selection


def init_weights(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            torch.nn.init.kaiming_normal_(m.weight.data, 0.0)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias.data)
        elif isinstance(m, nn.Linear):
            torch.nn.init.normal_(m.weight.data, 0.0, 0.01)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias.data)
        elif isinstance(m, nn.BatchNorm2d):
            torch.nn.init.constant_(m.weight.data, 1.0)
            torch.nn.init.zeros_(m.bias.data)
        # elif isinstance(m, nn.LSTM):
        #     torch.nn.init.xavier_normal_(m.weight.data, gain=1.0)
        #     if m.bias is not None:
        #         torch.nn.init.zeros_(m.bias.data)
        # elif isinstance(m, nn.Embedding):
        #     torch.nn.init.normal_(m.weight.data, 0.0, 0.01)
