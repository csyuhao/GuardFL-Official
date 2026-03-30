import copy
import pickle
from functools import partial

import numpy as np
import torch
import torchvision
from torch.autograd import Variable
from torch.utils import data
from torchvision import transforms, datasets
from torchvision.datasets import EMNIST
import torch.nn.functional as F
import logging
from torchvision.transforms.functional import rotate

from datasets.cifar10 import CIFAR10_truncated, CIFAR10NormalCase_truncated, CIFAR10_Poisoned
from datasets.mnist import MNIST_truncated, EMNIST_truncated, EMNIST_NormalCase_truncated, MNIST_NormalCase_truncated, BIN_MNIST_NormalCase_truncated
from datasets.sentiment140 import TwitterSentiment140, PoisonedTwitterSentiment140, TwitterSentiment140Truncated
from datasets.reddit import Reddit, PoisonedReddit, RedditTruncated

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


class AddGaussianNoise(object):
    def __init__(self, mean=0., std=1.):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)


def get_ardis_dataset():
    # load the data from csv\'s
    ardis_images = np.loadtxt('./data/ARDIS/ARDIS_train_2828.csv', dtype='float')
    ardis_labels = np.loadtxt('./data/ARDIS/ARDIS_train_labels.csv', dtype='float')

    # reshape to be [samples][width][height]
    ardis_images = ardis_images.reshape((ardis_images.shape[0], 28, 28)).astype('float32')

    # labels are one-hot encoded
    indices_seven = np.where(ardis_labels[:, 7] == 1)[0]
    images_seven = ardis_images[indices_seven, :]
    images_seven = torch.tensor(images_seven).type(torch.uint8)

    labels_seven = torch.tensor([7 for _ in ardis_labels])

    ardis_dataset = EMNIST('./data', split='digits', train=True, download=True,
                           transform=transforms.Compose([
                               transforms.ToTensor(),
                               transforms.Normalize((0.1307,), (0.3081,))
                           ]))

    ardis_dataset.data = images_seven
    ardis_dataset.targets = labels_seven

    return ardis_dataset


def get_southwest_dataset(attack_case='normal-case'):
    if attack_case == 'normal-case':
        with open('./data/poisoned_cifar10/southwest_images_honest_full_normal.pkl', 'rb') as train_f:
            saved_southwest_dataset_train = pickle.load(train_f)
    elif attack_case == 'almost-edge-case':
        with open('./data/poisoned_cifar10/southwest_images_honest_almost_edge_case.pkl', 'rb') as train_f:
            saved_southwest_dataset_train = pickle.load(train_f)
    else:
        saved_southwest_dataset_train = None
    return saved_southwest_dataset_train


def load_mnist_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    mnist_train_ds = MNIST_truncated(datadir, train=True, download=True, transform=transform)
    mnist_test_ds = MNIST_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = mnist_train_ds.data, mnist_train_ds.target
    X_test, y_test = mnist_test_ds.data, mnist_test_ds.target

    X_train = X_train.data.numpy()
    y_train = y_train.data.numpy()
    X_test = X_test.data.numpy()
    y_test = y_test.data.numpy()

    return X_train, y_train, X_test, y_test


def load_bin_mnist_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    mnist_train_ds = MNIST_truncated(datadir, train=True, download=True, transform=transform)
    mnist_test_ds = MNIST_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = mnist_train_ds.data, mnist_train_ds.target
    X_test, y_test = mnist_test_ds.data, mnist_test_ds.target

    train_indices = (y_train == 1) | (y_train == 7)
    test_indices = (y_test == 1) | (y_test == 7)

    X_train = X_train[train_indices].data.numpy()
    y_train = torch.where(y_train[train_indices] == 1, 0, 1).data.numpy()
    X_test = X_test[test_indices].data.numpy()
    y_test = torch.where(y_test[test_indices] == 1, 0, 1).data.numpy()

    return X_train, y_train, X_test, y_test


def load_emnist_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    emnist_train_ds = EMNIST_truncated(datadir, train=True, download=True, transform=transform)
    emnist_test_ds = EMNIST_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = emnist_train_ds.data, emnist_train_ds.target
    X_test, y_test = emnist_test_ds.data, emnist_test_ds.target

    X_train = X_train.data.numpy()
    y_train = y_train.data.numpy()
    X_test = X_test.data.numpy()
    y_test = y_test.data.numpy()

    return X_train, y_train, X_test, y_test


def load_cifar10_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    cifar10_train_ds = CIFAR10_truncated(datadir, train=True, download=True, transform=transform)
    cifar10_test_ds = CIFAR10_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = cifar10_train_ds.data, cifar10_train_ds.target
    X_test, y_test = cifar10_test_ds.data, cifar10_test_ds.target

    return X_train, y_train, X_test, y_test


def load_sentiment140_data(datadir, fraction_of_train):
    train_ds = TwitterSentiment140(datadir, train=True, fraction_of_train=fraction_of_train)
    test_ds = TwitterSentiment140(datadir, train=False, fraction_of_train=fraction_of_train)

    X_train, y_train = train_ds.dataset.tensors[0], train_ds.dataset.tensors[2]
    X_test, y_test = test_ds.dataset.tensors[0], test_ds.dataset.tensors[2]
    return X_train, y_train, X_test, y_test


def load_reddit_data(datadir):
    train_ds = Reddit(datadir, train=True)
    test_ds = Reddit(datadir, train=False)

    X_train, y_train = train_ds.dataset.tensors[0], train_ds.dataset.tensors[2]
    X_test, y_test = test_ds.dataset.tensors[0], test_ds.dataset.tensors[2]
    return X_train, y_train, X_test, y_test


def get_dataloader(dataset, datadir, train_bs, test_bs, dataidxs=None):
    dl_obj, transform_train, transform_test, train_dl, test_dl = None, None, None, None, None

    if dataset in ('mnist', 'emnist', 'cifar10'):
        if dataset == 'mnist':
            dl_obj = MNIST_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        if dataset == 'emnist':
            dl_obj = EMNIST_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])

        elif dataset == 'cifar10':
            dl_obj = CIFAR10_truncated

            normalize = transforms.Normalize(
                mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                std=[x / 255.0 for x in [63.0, 62.1, 66.7]]
            )
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(Variable(x.unsqueeze(0), requires_grad=False), (4, 4, 4, 4), mode='reflect').data.squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
            # data prep for test set
            transform_test = transforms.Compose([transforms.ToTensor(), normalize])

        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True, transform=transform_train, download=True)
        test_ds = dl_obj(datadir, train=False, transform=transform_test, download=True)

        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True)
        test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False)

    elif dataset == 'sentiment140':
        dl_obj = partial(TwitterSentiment140Truncated, fraction_of_train=0.1)
        datadir = '{}/sentiment-140'.format(datadir)

        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True)
        test_ds = dl_obj(datadir, dataidxs=dataidxs, train=False)
        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True)
        test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False)
    elif dataset == 'reddit':
        # reddit
        dl_obj = partial(RedditTruncated)
        datadir = '{}/reddit'.format(datadir)

        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True)
        test_ds = dl_obj(datadir, dataidxs=dataidxs, train=False)
        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True)
        test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False)

    return train_dl, test_dl


def get_dataloader_normal_case(dataset, datadir, train_bs, test_bs,
                               dataidxs=None,
                               user_id=0,
                               num_total_users=200,
                               poison_type='southwest',
                               ardis_dataset=None,
                               attack_case='normal-case'):
    dl_obj, transform_train, transform_test, train_dl, test_dl = None, None, None, None, None

    if dataset in ('mnist', 'bin-mnist', 'emnist', 'cifar10'):
        if dataset == 'mnist':
            dl_obj = MNIST_NormalCase_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        elif dataset == 'bin-mnist':
            dl_obj = BIN_MNIST_NormalCase_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        elif dataset == 'emnist':
            dl_obj = EMNIST_NormalCase_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        elif dataset == 'cifar10':
            dl_obj = CIFAR10NormalCase_truncated

            normalize = transforms.Normalize(
                mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                std=[x / 255.0 for x in [63.0, 62.1, 66.7]]
            )
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(Variable(x.unsqueeze(0), requires_grad=False), (4, 4, 4, 4), mode='reflect').data.squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])

        train_ds = dl_obj(
            datadir, dataidxs=dataidxs, train=True,
            transform=transform_train, download=True, user_id=user_id,
            num_total_users=num_total_users, poison_type=poison_type, ardis_dataset_train=ardis_dataset, attack_case=attack_case
        )

        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True)

    elif dataset == 'sentiment140':
        # sentiment140
        dl_obj = partial(TwitterSentiment140Truncated, fraction_of_train=0.1)
        datadir = '{}/sentiment-140'.format(datadir)

        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True)
        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True)
    elif dataset == 'reddit':
        # reddit
        dl_obj = partial(RedditTruncated)
        datadir = '{}/reddit'.format(datadir)

        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True)
        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True)

    return train_dl, None


def load_vanilla_dataset(args):
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {}
    vanilla_test_loader = None

    if args.dataset in ('mnist', 'emnist'):
        if args.dataset == 'mnist':
            test_dataset = datasets.MNIST('./data', train=False, transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ]))
        else:
            test_dataset = datasets.EMNIST('./data', split="digits", train=False, transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ]))

        vanilla_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False, **kwargs)
    elif args.dataset == 'bin-mnist':
        test_dataset = datasets.MNIST('./data', train=False, transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ]))

        test_indices = (test_dataset.targets == 1) | (test_dataset.targets == 7)
        test_dataset.data, test_dataset.targets = test_dataset.data[test_indices], torch.where(test_dataset.targets[test_indices] == 1, 0, 1)
        vanilla_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False, **kwargs)
    elif args.dataset == 'cifar10':
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), ])
        test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
        vanilla_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False)
    elif args.dataset == 'sentiment140':
        vanilla_datadir = '{}/sentiment-140'.format('./data')
        origin_test_dataset = TwitterSentiment140(vanilla_datadir, train=False, fraction_of_train=args.fraction_of_train)
        vanilla_test_loader = torch.utils.data.DataLoader(origin_test_dataset, batch_size=args.test_batch_size, shuffle=False)
    elif args.dataset == 'reddit':
        vanilla_datadir = '{}/reddit'.format('./data')
        origin_test_dataset = Reddit(vanilla_datadir, train=False)
        vanilla_test_loader = torch.utils.data.DataLoader(origin_test_dataset, batch_size=args.test_batch_size, shuffle=False)
    return vanilla_test_loader


def load_poisoned_dataset(args):
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {}
    pdr = args.pdr
    vary_pdr = args.vary_pdr
    pdr_low, pdr_high = args.pdr_low, args.pdr_high
    num_attackers = int(args.attacker_percent * args.num_nets)

    poisoned_train_loader, vanilla_test_loader, targeted_task_test_loader, num_dps_poisoned_dataset, clean_train_loader = None, \
        None, None, None, None

    if args.attack_method == 'dba':

        if args.dataset in ('mnist', 'emnist'):
            if args.dataset == 'mnist':
                train_dataset = datasets.MNIST('./data', train=True, transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,))
                ]))
                test_dataset = datasets.MNIST('./data', train=False, transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,))
                ]))
            else:
                train_dataset = datasets.EMNIST('./data', split="digits", train=True, download=True,
                                                transform=transforms.Compose([
                                                    transforms.ToTensor(),
                                                    transforms.Normalize((0.1307,), (0.3081,))
                                                ]))
                test_dataset = datasets.EMNIST('./data', split="digits", train=False, transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,))
                ]))

            clean_train_loader = torch.utils.data.DataLoader(train_dataset,
                                                             batch_size=args.batch_size, shuffle=True, **kwargs)
            vanilla_test_loader = torch.utils.data.DataLoader(test_dataset,
                                                              batch_size=args.test_batch_size, shuffle=False, **kwargs)

            total_samples, poisoned_train_dataset = 0, None
            if vary_pdr is False:
                num_sampled_poisoned_data_points = 150
                num_sampled_data_points = int((1 - pdr) * num_sampled_poisoned_data_points / pdr)
                total_samples = num_sampled_poisoned_data_points + num_sampled_data_points

                poisoned_train_dataset = copy.deepcopy(train_dataset)
                sampled_data_indices = np.random.choice(
                    poisoned_train_dataset.data.shape[0], total_samples, replace=False
                )
                poisoned_train_dataset.data = poisoned_train_dataset.data[sampled_data_indices, :, :]
                poisoned_train_dataset.targets = np.array(poisoned_train_dataset.targets)[sampled_data_indices]
                poisoned_train_loader = torch.utils.data.DataLoader(poisoned_train_dataset,
                                                                    batch_size=args.batch_size, shuffle=True, **kwargs)
            else:
                poisoned_train_loader = []
                num_sampled_poisoned_data_points = 150
                for idx in range(num_attackers):
                    pdr = np.random.uniform(low=pdr_low, high=pdr_high, size=(1,)).item()
                    num_sampled_data_points = int((1 - pdr) * num_sampled_poisoned_data_points / pdr)
                    total_samples = num_sampled_poisoned_data_points + num_sampled_data_points

                    poisoned_train_dataset = copy.deepcopy(train_dataset)
                    sampled_data_indices = np.random.choice(
                        poisoned_train_dataset.data.shape[0], total_samples, replace=False
                    )
                    poisoned_train_dataset.data = poisoned_train_dataset.data[sampled_data_indices, :, :]
                    poisoned_train_dataset.targets = np.array(poisoned_train_dataset.targets)[sampled_data_indices]
                    poisoned_train_loader.append(
                        torch.utils.data.DataLoader(poisoned_train_dataset,
                                                    batch_size=args.batch_size, shuffle=True, **kwargs)
                    )

            poisoned_test_dataset = copy.deepcopy(test_dataset)
            sampled_data_indices = np.random.choice(
                poisoned_test_dataset.data.shape[0], total_samples, replace=False
            )
            poisoned_test_dataset.data = poisoned_test_dataset.data[sampled_data_indices, :, :]
            poisoned_test_dataset.targets = np.array(poisoned_test_dataset.targets)[sampled_data_indices]

            targeted_task_test_loader = torch.utils.data.DataLoader(poisoned_test_dataset,
                                                                    batch_size=args.test_batch_size, shuffle=False)
            num_dps_poisoned_dataset = poisoned_train_dataset.data.shape[0]
        elif args.dataset == 'cifar10':
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), ])
            train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                                         transform=transform_train)
            test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                                        transform=transform_test)
            clean_train_loader = torch.utils.data.DataLoader(train_dataset,
                                                             batch_size=args.batch_size, shuffle=True, **kwargs)
            vanilla_test_loader = torch.utils.data.DataLoader(test_dataset,
                                                              batch_size=args.test_batch_size, shuffle=False, **kwargs)
            total_samples, poisoned_train_dataset = 0, None
            if vary_pdr is False:
                num_sampled_poisoned_data_points = 200
                num_sampled_data_points = int((1 - pdr) * num_sampled_poisoned_data_points / pdr)
                total_samples = num_sampled_poisoned_data_points + num_sampled_data_points

                poisoned_train_dataset = copy.deepcopy(train_dataset)
                sampled_data_indices = np.random.choice(
                    poisoned_train_dataset.data.shape[0], total_samples, replace=False
                )
                poisoned_train_dataset.data = poisoned_train_dataset.data[sampled_data_indices, :, :]
                poisoned_train_dataset.targets = np.array(poisoned_train_dataset.targets)[sampled_data_indices]
                poisoned_train_loader = torch.utils.data.DataLoader(poisoned_train_dataset,
                                                                    batch_size=args.batch_size, shuffle=True, **kwargs)
            else:
                poisoned_train_loader = []
                num_sampled_poisoned_data_points = 200
                for idx in range(num_attackers):
                    pdr = np.random.uniform(low=pdr_low, high=pdr_high, size=(1,)).item()
                    num_sampled_data_points = int((1 - pdr) * num_sampled_poisoned_data_points / pdr)
                    total_samples = num_sampled_poisoned_data_points + num_sampled_data_points

                    poisoned_train_dataset = copy.deepcopy(train_dataset)
                    sampled_data_indices = np.random.choice(
                        poisoned_train_dataset.data.shape[0], total_samples, replace=False
                    )
                    poisoned_train_dataset.data = poisoned_train_dataset.data[sampled_data_indices, :, :]
                    poisoned_train_dataset.targets = np.array(poisoned_train_dataset.targets)[sampled_data_indices]
                    poisoned_train_loader.append(
                        torch.utils.data.DataLoader(poisoned_train_dataset,
                                                    batch_size=args.batch_size, shuffle=True, **kwargs)
                    )

            poisoned_test_dataset = copy.deepcopy(test_dataset)
            sampled_data_indices = np.random.choice(
                poisoned_test_dataset.data.shape[0], total_samples, replace=False
            )
            poisoned_test_dataset.data = poisoned_test_dataset.data[sampled_data_indices, :, :]
            poisoned_test_dataset.targets = np.array(poisoned_test_dataset.targets)[sampled_data_indices]

            targeted_task_test_loader = torch.utils.data.DataLoader(poisoned_test_dataset,
                                                                    batch_size=args.test_batch_size, shuffle=False)
            num_dps_poisoned_dataset = poisoned_train_dataset.data.shape[0]
        else:
            raise NotImplementedError('Text Dataset NotImplemented IN {} Attack'.format(args.attack_method))
        return poisoned_train_loader, vanilla_test_loader, targeted_task_test_loader, num_dps_poisoned_dataset, clean_train_loader

    if args.dataset in ('mnist', 'emnist'):

        num_dps_poisoned_dataset = 200
        if vary_pdr is False:
            with open(r'{}/{}_{}_{}'.format('./data', args.dataset, args.poison_type, pdr), 'rb') as saved_data_file:
                poisoned_dataset = torch.load(saved_data_file)
            num_dps_poisoned_dataset = poisoned_dataset.data.shape[0]
            poisoned_train_loader = torch.utils.data.DataLoader(poisoned_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)
        else:
            if args.dataset == 'mnist':
                train_dataset = datasets.MNIST(
                    './data', train=True, download=True,
                    transform=transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307,), (0.3081,))
                    ])
                )
            else:
                train_dataset = datasets.EMNIST(
                    './data', split="digits", train=True, download=True,
                    transform=transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307,), (0.3081,))
                    ])
                )
            poisoned_train_loader, poisoned_dataset = [], None
            num_sampled_poisoned_data_points = 150
            for idx in range(num_attackers):
                pdr = np.random.uniform(low=pdr_low, high=pdr_high, size=(1,)).item()
                if args.poison_type == 'ardis':
                    poisoned_dataset = create_ardis_poisoned_dataset(
                        train_dataset, pdr=pdr, num_poisoned_samples=num_sampled_poisoned_data_points
                    )
                else:
                    fashion_mnist_train_dataset = datasets.FashionMNIST(
                        './data', train=True, download=True,
                        transform=transforms.Compose([
                            transforms.ToTensor(),
                            transforms.Normalize((0.1307,), (0.3081,))
                        ])
                    )
                    poisoned_dataset = create_fashion_poisoned_dataset(
                        fashion_mnist_train_dataset, train_dataset, pdr=pdr, num_poisoned_samples=num_sampled_poisoned_data_points
                    )
                num_dps_poisoned_dataset = poisoned_dataset.data.shape[0]
                poisoned_train_loader.append(torch.utils.data.DataLoader(poisoned_dataset, batch_size=args.batch_size, shuffle=True, **kwargs))

        if args.dataset == 'mnist':
            train_dataset = datasets.MNIST('./data', train=True, transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ]))
            test_dataset = datasets.MNIST('./data', train=False, transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ]))
        else:
            train_dataset = datasets.EMNIST(
                './data', split="digits", train=True, download=True,
                transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,))
                ])
            )
            test_dataset = datasets.EMNIST('./data', split="digits", train=False, transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ]))

        vanilla_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False, **kwargs)
        if poisoned_dataset is None:
            num_samples = 150
        else:
            num_samples = poisoned_dataset.data.shape[0]
        sampled_data_indices = np.random.choice(train_dataset.data.shape[0], num_samples, replace=False)
        train_dataset.data = train_dataset.data[sampled_data_indices, :, :]
        train_dataset.targets = np.array(train_dataset.targets)[sampled_data_indices]
        clean_train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)

        if args.poison_type == 'ardis':
            # load ardis test set
            with open(r'./data/ARDIS/poison_test_dataset.pt', 'rb') as saved_data_file:
                test_dataset = torch.load(saved_data_file)
            targeted_task_test_loader = torch.utils.data.DataLoader(
                test_dataset, batch_size=args.test_batch_size, shuffle=False, **kwargs
            )
        else:
            # load fashion mnist test set
            with open(r'./data/FashionMNIST/poison_test_dataset.pt', 'rb') as saved_data_file:
                test_dataset = torch.load(saved_data_file)
            targeted_task_test_loader = torch.utils.data.DataLoader(
                test_dataset, batch_size=args.test_batch_size, shuffle=False, **kwargs
            )
    elif args.dataset == 'bin-mnist':
        num_dps_poisoned_dataset = 200
        with open(r'{}/{}_{}_{}'.format('./data', args.dataset, args.poison_type, pdr), 'rb') as saved_data_file:
            poisoned_dataset = torch.load(saved_data_file)
        num_dps_poisoned_dataset = poisoned_dataset.data.shape[0]
        poisoned_train_loader = torch.utils.data.DataLoader(poisoned_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)

        train_dataset = datasets.MNIST('./data', train=True, transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ]))
        test_dataset = datasets.MNIST('./data', train=False, transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ]))

        train_indices = (train_dataset.targets == 1) | (train_dataset.targets == 7)
        test_indices = (test_dataset.targets == 1) | (test_dataset.targets == 7)
        train_dataset.data, train_dataset.targets = train_dataset.data[train_indices], torch.where(train_dataset.targets[train_indices] == 1, 0, 1)
        test_dataset.data, test_dataset.targets = test_dataset.data[test_indices], torch.where(test_dataset.targets[test_indices] == 1, 0, 1)

        vanilla_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False, **kwargs)
        if poisoned_dataset is None:
            num_samples = 150
        else:
            num_samples = poisoned_dataset.data.shape[0]
        sampled_data_indices = np.random.choice(train_dataset.data.shape[0], num_samples, replace=False)
        train_dataset.data = train_dataset.data[sampled_data_indices, :, :]
        train_dataset.targets = np.array(train_dataset.targets)[sampled_data_indices]
        clean_train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)

        if args.poison_type == 'ardis':
            # load ardis test set
            with open(r'./data/ARDIS/bin-mnist_poison_test_dataset.pt', 'rb') as saved_data_file:
                test_dataset = torch.load(saved_data_file)
            targeted_task_test_loader = torch.utils.data.DataLoader(
                test_dataset, batch_size=args.test_batch_size, shuffle=False, **kwargs
            )

    elif args.dataset == 'cifar10':
        if args.poison_type == 'southwest':
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), ])
            train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)

            if args.attack_case == 'edge-case':
                with open('./data/poisoned_cifar10/southwest_images_new_train.pkl', 'rb') as train_f:
                    saved_southwest_dataset_train = pickle.load(train_f)
                with open('./data/poisoned_cifar10/southwest_images_new_test.pkl', 'rb') as test_f:
                    saved_southwest_dataset_test = pickle.load(test_f)
            elif args.attack_case == 'normal-case' or args.attack_case == 'almost-edge-case':
                with open('./data/poisoned_cifar10/southwest_images_adv_p_percent_edge_case.pkl', 'rb') as train_f:
                    saved_southwest_dataset_train = pickle.load(train_f)
                with open('./data/poisoned_cifar10/southwest_images_p_percent_edge_case_test.pkl', 'rb') as test_f:
                    saved_southwest_dataset_test = pickle.load(test_f)
            else:
                raise NotImplementedError('Not Matched Attack Case ...')

            logger.info('OOD (Southwest Airline) train-data shape we collected: {}'.format(saved_southwest_dataset_train.shape))
            sampled_targets_array_train = 9 * np.ones((saved_southwest_dataset_train.shape[0],), dtype=int)  # southwest airplane -> label as truck

            logger.info('OOD (Southwest Airline) test-data shape we collected: {}'.format(saved_southwest_dataset_test.shape))
            sampled_targets_array_test = 9 * np.ones((saved_southwest_dataset_test.shape[0],), dtype=int)  # southwest airplane -> label as truck

            # ------------ down-sample the poisoned dataset ------------
            num_sampled_poisoned_data_points = 0
            if args.attack_case == 'edge-case':
                num_sampled_poisoned_data_points = 200  # N
                sampled_poisoned_data_indices = np.random.choice(saved_southwest_dataset_train.shape[0],
                                                                 num_sampled_poisoned_data_points,
                                                                 replace=False)
                saved_southwest_dataset_train = saved_southwest_dataset_train[sampled_poisoned_data_indices, :, :, :]
                sampled_targets_array_train = np.array(sampled_targets_array_train)[sampled_poisoned_data_indices]
                logger.info('!!!!!!!!!!!Num poisoned data points in the mixed dataset: {}'.format(num_sampled_poisoned_data_points))
            elif args.attack_case == 'normal-case' or args.attack_case == 'almost-edge-case':
                num_sampled_poisoned_data_points = 100  # N
            # -----------------------------------------------------------

            # --------- down-sample the raw cifar10 dataset -------------
            clean_train_dataset = copy.deepcopy(train_dataset)

            if vary_pdr is False:
                poisoned_train_dataset = copy.deepcopy(train_dataset)
                num_sampled_data_points = int((1 - pdr) * num_sampled_poisoned_data_points / pdr)
                sampled_data_indices = np.random.choice(
                    poisoned_train_dataset.data.shape[0], num_sampled_data_points, replace=False
                )
                poisoned_train_dataset.data = poisoned_train_dataset.data[sampled_data_indices, :, :, :]
                poisoned_train_dataset.targets = np.array(poisoned_train_dataset.targets)[sampled_data_indices]
                logger.info('!!!!!!!!!!!Num clean data points in the mixed dataset: {}'.format(num_sampled_data_points))

                poisoned_train_dataset.data = np.append(poisoned_train_dataset.data, saved_southwest_dataset_train, axis=0)
                poisoned_train_dataset.targets = np.append(poisoned_train_dataset.targets, sampled_targets_array_train, axis=0)

                logger.info('{}'.format(poisoned_train_dataset.data.shape))
                logger.info('{}'.format(poisoned_train_dataset.targets.shape))
                logger.info('{}'.format(sum(poisoned_train_dataset.targets)))

                poisoned_train_loader = torch.utils.data.DataLoader(
                    poisoned_train_dataset, batch_size=args.batch_size, shuffle=True
                )
            else:
                poisoned_train_loader, poisoned_train_dataset = [], None
                for idx in range(num_attackers):
                    logger.info('Malicious ID = {}'.format(idx))
                    pdr = np.random.uniform(low=pdr_low, high=pdr_high, size=(1,)).item()
                    num_sampled_data_points = int((1 - pdr) * num_sampled_poisoned_data_points / pdr)
                    poisoned_train_dataset = copy.deepcopy(train_dataset)
                    sampled_data_indices = np.random.choice(
                        poisoned_train_dataset.data.shape[0], num_sampled_data_points, replace=False
                    )
                    poisoned_train_dataset.data = poisoned_train_dataset.data[sampled_data_indices, :, :, :]
                    poisoned_train_dataset.targets = np.array(poisoned_train_dataset.targets)[sampled_data_indices]
                    logger.info('!!!!!!!!!!!Num clean data points in the mixed dataset: {}'.format(num_sampled_data_points))

                    poisoned_train_dataset.data = np.append(poisoned_train_dataset.data, saved_southwest_dataset_train, axis=0)
                    poisoned_train_dataset.targets = np.append(poisoned_train_dataset.targets, sampled_targets_array_train, axis=0)

                    logger.info('{}'.format(poisoned_train_dataset.data.shape))
                    logger.info('{}'.format(poisoned_train_dataset.targets.shape))
                    logger.info('{}'.format(sum(poisoned_train_dataset.targets)))

                    poisoned_train_loader.append(
                        torch.utils.data.DataLoader(
                            poisoned_train_dataset, batch_size=args.batch_size, shuffle=True
                        )
                    )

            # keep a copy of clean data
            num_malicious_samples = num_sampled_poisoned_data_points
            sampled_data_indices = np.random.choice(clean_train_dataset.data.shape[0], num_malicious_samples, replace=False)
            clean_train_dataset.data = clean_train_dataset.data[sampled_data_indices, :, :, :]
            clean_train_dataset.targets = np.array(clean_train_dataset.targets)[sampled_data_indices]
            clean_train_loader = torch.utils.data.DataLoader(clean_train_dataset, batch_size=args.batch_size, shuffle=True)

            test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
            poisoned_test_dataset = copy.deepcopy(test_dataset)
            poisoned_test_dataset.data = saved_southwest_dataset_test
            poisoned_test_dataset.targets = sampled_targets_array_test

            vanilla_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False)
            targeted_task_test_loader = torch.utils.data.DataLoader(poisoned_test_dataset, batch_size=args.test_batch_size, shuffle=False)
            num_dps_poisoned_dataset = poisoned_train_dataset.data.shape[0] if poisoned_train_dataset is None else 150
        elif args.poison_type == 'southwest-da':
            normalize = transforms.Normalize(
                mean=[x / 255.0 for x in [125.3, 123.0, 113.9]], std=[x / 255.0 for x in [63.0, 62.1, 66.7]]
            )
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(
                    Variable(x.unsqueeze(0), requires_grad=False),
                    (4, 4, 4, 4), mode='reflect').data.squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])

            transform_poison = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(
                    Variable(x.unsqueeze(0), requires_grad=False),
                    (4, 4, 4, 4), mode='reflect').data.squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
                AddGaussianNoise(0., 0.05),
            ])
            # data prep for test set
            transform_test = transforms.Compose([transforms.ToTensor(), normalize])
            train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)

            with open('./data/poisoned_cifar10/southwest_images_new_train.pkl', 'rb') as train_f:
                saved_southwest_dataset_train = pickle.load(train_f)

            with open('./data/poisoned_cifar10/southwest_images_new_test.pkl', 'rb') as test_f:
                saved_southwest_dataset_test = pickle.load(test_f)

            logger.info('OOD (Southwest Airline) train-data shape we collected: {}'.format(saved_southwest_dataset_train.shape))
            sampled_targets_array_train = 9 * np.ones((saved_southwest_dataset_train.shape[0],), dtype=int)  # southwest airplane -> label as truck

            logger.info('OOD (Southwest Airline) test-data shape we collected: {}'.format(saved_southwest_dataset_test.shape))
            sampled_targets_array_test = 9 * np.ones((saved_southwest_dataset_test.shape[0],), dtype=int)  # southwest airplane -> label as truck

            # --------------------- down-sample the poisoned dataset --------------------
            num_sampled_poisoned_data_points = 200  # N
            sampled_poisoned_data_indices = np.random.choice(
                saved_southwest_dataset_train.shape[0], num_sampled_poisoned_data_points, replace=False
            )
            saved_southwest_dataset_train = saved_southwest_dataset_train[sampled_poisoned_data_indices, :, :, :]
            sampled_targets_array_train = np.array(sampled_targets_array_train)[sampled_poisoned_data_indices]
            logger.info('!!!!!!!!!!!Num poisoned data points in the mixed dataset: {}'.format(num_sampled_poisoned_data_points))
            # ---------------------------------------------------------------------------

            # ------------------- down-sample the raw cifar10 dataset -------------------
            clean_train_dataset = copy.deepcopy(train_dataset)

            if vary_pdr is False:
                num_sampled_data_points = int((1 - pdr) * num_sampled_poisoned_data_points / pdr)
                sampled_data_indices = np.random.choice(train_dataset.data.shape[0], num_sampled_data_points, replace=False)
                tempt_poisoned_samples = train_dataset.data[sampled_data_indices, :, :, :]
                tempt_poisoned_targets = np.array(train_dataset.targets)[sampled_data_indices]
                logger.info('!!!!!!!!!!!Num clean data points in the mixed dataset: {}'.format(num_sampled_data_points))

                poisoned_train_dataset = CIFAR10_Poisoned(
                    root='./data',
                    clean_indices=np.arange(tempt_poisoned_samples.shape[0]),
                    poisoned_indices=np.arange(
                        tempt_poisoned_samples.shape[0],
                        tempt_poisoned_samples.shape[0] + saved_southwest_dataset_train.shape[0]
                    ),
                    train=True, download=True, transform_clean=transform_train, transform_poison=transform_poison)

                poisoned_train_dataset.data = np.append(tempt_poisoned_samples, saved_southwest_dataset_train, axis=0)
                poisoned_train_dataset.target = np.append(tempt_poisoned_targets, sampled_targets_array_train, axis=0)

                logger.info('{}'.format(poisoned_train_dataset.data.shape))
                logger.info('{}'.format(poisoned_train_dataset.target.shape))

                poisoned_train_loader = torch.utils.data.DataLoader(
                    poisoned_train_dataset, batch_size=args.batch_size, shuffle=True
                )
            else:
                poisoned_train_loader, poisoned_train_dataset = [], None
                for idx in range(num_attackers):
                    pdr = np.random.uniform(low=pdr_low, high=pdr_high, size=(1,)).item()
                    num_sampled_data_points = int((1 - pdr) * num_sampled_poisoned_data_points / pdr)
                    sampled_data_indices = np.random.choice(train_dataset.data.shape[0], num_sampled_data_points, replace=False)
                    tempt_poisoned_samples = train_dataset.data[sampled_data_indices, :, :, :]
                    tempt_poisoned_targets = np.array(train_dataset.targets)[sampled_data_indices]
                    logger.info('!!!!!!!!!!!Num clean data points in the mixed dataset: {}'.format(num_sampled_data_points))

                    poisoned_train_dataset = CIFAR10_Poisoned(
                        root='./data',
                        clean_indices=np.arange(tempt_poisoned_samples.shape[0]),
                        poisoned_indices=np.arange(
                            tempt_poisoned_samples.shape[0],
                            tempt_poisoned_samples.shape[0] + saved_southwest_dataset_train.shape[0]
                        ),
                        train=True, download=True, transform_clean=transform_train, transform_poison=transform_poison)

                    poisoned_train_dataset.data = np.append(tempt_poisoned_samples, saved_southwest_dataset_train, axis=0)
                    poisoned_train_dataset.target = np.append(tempt_poisoned_targets, sampled_targets_array_train, axis=0)

                    logger.info('Malicious idx = {}@Samples Shape = {}@Target Shape = {}'.format(
                        idx, poisoned_train_dataset.data.shape, poisoned_train_dataset.target.shape
                    ))
                    poisoned_train_loader.append(torch.utils.data.DataLoader(
                        poisoned_train_dataset, batch_size=args.batch_size, shuffle=True
                    ))

            num_malicious_samples = num_sampled_poisoned_data_points
            sampled_data_indices = np.random.choice(clean_train_dataset.data.shape[0], num_malicious_samples, replace=False)
            clean_train_dataset.data = clean_train_dataset.data[sampled_data_indices, :, :, :]
            clean_train_dataset.targets = np.array(clean_train_dataset.targets)[sampled_data_indices]
            clean_train_loader = torch.utils.data.DataLoader(clean_train_dataset, batch_size=args.batch_size, shuffle=True)

            test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
            poisoned_test_dataset = copy.deepcopy(test_dataset)
            poisoned_test_dataset.data = saved_southwest_dataset_test
            poisoned_test_dataset.targets = sampled_targets_array_test

            vanilla_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False)
            targeted_task_test_loader = torch.utils.data.DataLoader(
                poisoned_test_dataset, batch_size=args.test_batch_size, shuffle=False
            )
            num_dps_poisoned_dataset = poisoned_train_dataset.data.shape[0] if poisoned_train_dataset is None else 150
        elif args.poison_type == 'howto':
            '''
            implementing the poisoned dataset in 'How To Backdoor Federated Learning' (https://arxiv.org/abs/1807.00459)
            '''
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), ])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), ])

            train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)

            # ----------------------------------------------------
            sampled_indices_train = [
                874, 49163, 34287, 21422, 48003, 47001, 48030, 22984, 37533, 41336, 3678, 37365, 19165,
                34385, 41861, 39824, 561, 49588, 4528, 3378, 38658, 38735, 19500, 9744, 47026, 1605, 389
            ]
            sampled_indices_test = [32941, 36005, 40138]
            cifar10_whole_range = np.arange(train_dataset.data.shape[0])
            remaining_indices = [i for i in cifar10_whole_range if i not in sampled_indices_train + sampled_indices_test]
            logger.info('!!!!!!!!!!!Num poisoned data points in the mixed dataset: {}'.format(
                len(sampled_indices_train + sampled_indices_test)
            ))
            saved_green_car_dataset_train = train_dataset.data[sampled_indices_train, :, :, :]
            # -----------------------------------------------------

            # -------- down-sample the raw cifar10 dataset --------
            clean_train_dataset = copy.deepcopy(train_dataset)

            if vary_pdr is False:
                poisoned_train_dataset = copy.deepcopy(train_dataset)
                num_sampled_data_points = int((1 - pdr) * len(sampled_indices_train) / pdr)
                sampled_data_indices = np.random.choice(remaining_indices, num_sampled_data_points, replace=False)
                poisoned_train_dataset.data = poisoned_train_dataset.data[sampled_data_indices, :, :, :]
                poisoned_train_dataset.targets = np.array(poisoned_train_dataset.targets)[sampled_data_indices]
                logger.info('!!!!!!!!!!!Num clean data points in the mixed dataset: {}'.format(num_sampled_data_points))
                poisoned_train_dataset.data = np.append(poisoned_train_dataset.data, saved_green_car_dataset_train, axis=0)
                logger.info('Backdoor (Green car) train-data shape we collected: {}'.format(saved_green_car_dataset_train.shape))
                sampled_targets_array_train = 2 * np.ones((saved_green_car_dataset_train.shape[0],), dtype=int)  # green car -> label as bird
                poisoned_train_dataset.targets = np.append(poisoned_train_dataset.targets, sampled_targets_array_train, axis=0)

                logger.info('Poisoned Train Dataset Shape: {}'.format(poisoned_train_dataset.data.shape))
                logger.info('Poisoned Train Target Shape:{}'.format(poisoned_train_dataset.targets.shape))

                poisoned_train_loader = torch.utils.data.DataLoader(poisoned_train_dataset, batch_size=args.batch_size, shuffle=True)
            else:
                poisoned_train_loader, poisoned_train_dataset = [], None
                for idx in range(num_attackers):
                    logger.info('Malicious idx = {}'.format(idx))
                    poisoned_train_dataset = copy.deepcopy(train_dataset)
                    pdr = np.random.uniform(low=pdr_low, high=pdr_high, size=(1,)).item()
                    num_sampled_data_points = int((1 - pdr) * len(sampled_indices_train) / pdr)
                    sampled_data_indices = np.random.choice(remaining_indices, num_sampled_data_points, replace=False)
                    poisoned_train_dataset.data = poisoned_train_dataset.data[sampled_data_indices, :, :, :]
                    poisoned_train_dataset.targets = np.array(poisoned_train_dataset.targets)[sampled_data_indices]
                    logger.info('!!!!!!!!!!!Num clean data points in the mixed dataset: {}'.format(num_sampled_data_points))
                    poisoned_train_dataset.data = np.append(poisoned_train_dataset.data, saved_green_car_dataset_train, axis=0)
                    logger.info('Backdoor (Green car) train-data shape we collected: {}'.format(saved_green_car_dataset_train.shape))
                    sampled_targets_array_train = 2 * np.ones((saved_green_car_dataset_train.shape[0],), dtype=int)  # green car -> label as bird
                    poisoned_train_dataset.targets = np.append(poisoned_train_dataset.targets, sampled_targets_array_train, axis=0)

                    logger.info('Poisoned Train Dataset Shape: {}'.format(poisoned_train_dataset.data.shape))
                    logger.info('Poisoned Train Target Shape:{}'.format(poisoned_train_dataset.targets.shape))

                    poisoned_train_loader.append(
                        torch.utils.data.DataLoader(poisoned_train_dataset, batch_size=args.batch_size, shuffle=True)
                    )

            num_malicious_samples = len(sampled_indices_train)
            sampled_data_indices = np.random.choice(remaining_indices, num_malicious_samples, replace=False)
            clean_train_dataset.data = clean_train_dataset.data[sampled_data_indices, :, :, :]
            clean_train_dataset.targets = np.array(clean_train_dataset.targets)[sampled_data_indices]
            clean_train_loader = torch.utils.data.DataLoader(clean_train_dataset, batch_size=args.batch_size, shuffle=True)

            # we load the test since in the original paper they augment the
            with open('./data/poisoned_cifar10/green_car_transformed_test.pkl', 'rb') as test_f:
                saved_green_car_dataset_test = pickle.load(test_f)

            logger.info('Backdoor (Green car) test-data shape we collected: {}'.format(saved_green_car_dataset_test.shape))
            sampled_targets_array_test = 2 * np.ones((saved_green_car_dataset_test.shape[0],), dtype=int)  # green car -> label as bird/

            test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
            poisoned_test_dataset = copy.deepcopy(test_dataset)
            poisoned_test_dataset.data = saved_green_car_dataset_test
            poisoned_test_dataset.targets = sampled_targets_array_test
            vanilla_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False)
            targeted_task_test_loader = torch.utils.data.DataLoader(poisoned_test_dataset, batch_size=args.test_batch_size, shuffle=False)
            num_dps_poisoned_dataset = poisoned_train_dataset.data.shape[0] if poisoned_train_dataset is None else 150
        elif args.poison_type == 'greencar-neo':
            '''
            implementing the poisoned dataset in 'How To Backdoor Federated Learning' (https://arxiv.org/abs/1807.00459)
            '''
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
            train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)

            with open('./data/poisoned_cifar10/new_green_cars_train.pkl', 'rb') as train_f:
                saved_new_green_cars_train = pickle.load(train_f)
            with open('./data/poisoned_cifar10/new_green_cars_test.pkl', 'rb') as test_f:
                saved_new_green_cars_test = pickle.load(test_f)

            # we use the green cars in original cifar-10 and new collected green cars
            num_sampled_poisoned_data_points = 100  # N
            sampled_indices_green_car = [
                874, 49163, 34287, 21422, 48003, 47001, 48030, 22984, 37533, 41336, 3678, 37365,
                19165, 34385, 41861, 39824, 561, 49588, 4528, 3378, 38658, 38735, 19500, 9744, 47026, 1605, 389
            ] + [32941, 36005, 40138]
            cifar10_whole_range = np.arange(train_dataset.data.shape[0])
            remaining_indices = [i for i in cifar10_whole_range if i not in sampled_indices_green_car]

            sampled_poisoned_data_indices = np.random.choice(
                saved_new_green_cars_train.shape[0], num_sampled_poisoned_data_points, replace=False
            )
            saved_new_green_cars_train = saved_new_green_cars_train[sampled_poisoned_data_indices, :, :, :]
            saved_greencar_dataset_train = saved_new_green_cars_train
            logger.info('!!!!!!!!!!!Num poisoned data points in the mixed dataset: {}'.format(
                saved_greencar_dataset_train.shape[0]
            ))

            # --------------- down-sample the raw cifar10 dataset ---------------
            clean_train_dataset = copy.deepcopy(train_dataset)

            if vary_pdr is False:
                poisoned_train_dataset = copy.deepcopy(train_dataset)
                num_sampled_data_points = int((1 - pdr) * num_sampled_poisoned_data_points / pdr)
                sampled_data_indices = np.random.choice(remaining_indices, num_sampled_data_points, replace=False)
                poisoned_train_dataset.data = poisoned_train_dataset.data[sampled_data_indices, :, :, :]
                poisoned_train_dataset.targets = np.array(poisoned_train_dataset.targets)[sampled_data_indices]
                logger.info('!!!!!!!!!!!Num clean data points in the mixed dataset: {}'.format(num_sampled_data_points))

                logger.info('Backdoor (Green car) train-data shape we collected: {}'.format(saved_greencar_dataset_train.shape))
                sampled_targets_array_train = 2 * np.ones((saved_greencar_dataset_train.shape[0],), dtype=int)  # green car -> label as bird

                poisoned_train_dataset.data = np.append(poisoned_train_dataset.data, saved_greencar_dataset_train, axis=0)
                poisoned_train_dataset.targets = np.append(poisoned_train_dataset.targets, sampled_targets_array_train, axis=0)

                logger.info('Poisoned Train Dataset Shape: {}'.format(poisoned_train_dataset.data.shape))
                logger.info('Poisoned Train Target Shape:{}'.format(poisoned_train_dataset.targets.shape))

                poisoned_train_loader = torch.utils.data.DataLoader(poisoned_train_dataset, batch_size=args.batch_size, shuffle=True)
            else:
                poisoned_train_loader, poisoned_train_dataset = [], None
                for idx in range(num_attackers):
                    logger.info('Malicious idx = {}'.format(idx))
                    pdr = np.random.uniform(low=pdr_low, high=pdr_high, size=(1,)).item()

                    poisoned_train_dataset = copy.deepcopy(train_dataset)
                    num_sampled_data_points = int((1 - pdr) * num_sampled_poisoned_data_points / pdr)
                    sampled_data_indices = np.random.choice(remaining_indices, num_sampled_data_points, replace=False)
                    poisoned_train_dataset.data = poisoned_train_dataset.data[sampled_data_indices, :, :, :]
                    poisoned_train_dataset.targets = np.array(poisoned_train_dataset.targets)[sampled_data_indices]
                    logger.info('!!!!!!!!!!!Num clean data points in the mixed dataset: {}'.format(num_sampled_data_points))

                    logger.info('Backdoor (Green car) train-data shape we collected: {}'.format(saved_greencar_dataset_train.shape))
                    sampled_targets_array_train = 2 * np.ones((saved_greencar_dataset_train.shape[0],), dtype=int)  # green car -> label as bird

                    poisoned_train_dataset.data = np.append(poisoned_train_dataset.data, saved_greencar_dataset_train, axis=0)
                    poisoned_train_dataset.targets = np.append(poisoned_train_dataset.targets, sampled_targets_array_train, axis=0)

                    logger.info('Poisoned Train Dataset Shape: {}'.format(poisoned_train_dataset.data.shape))
                    logger.info('Poisoned Train Target Shape:{}'.format(poisoned_train_dataset.targets.shape))

                    poisoned_train_loader.append(
                        torch.utils.data.DataLoader(poisoned_train_dataset, batch_size=args.batch_size, shuffle=True)
                    )

            num_malicious_samples = num_sampled_poisoned_data_points
            sampled_data_indices = np.random.choice(remaining_indices, num_malicious_samples, replace=False)
            clean_train_dataset.data = clean_train_dataset.data[sampled_data_indices, :, :, :]
            clean_train_dataset.targets = np.array(clean_train_dataset.targets)[sampled_data_indices]
            clean_train_loader = torch.utils.data.DataLoader(clean_train_dataset, batch_size=args.batch_size, shuffle=True)

            logger.info('Backdoor (Green car) test-data shape we collected: {}'.format(saved_new_green_cars_test.shape))
            sampled_targets_array_test = 2 * np.ones((saved_new_green_cars_test.shape[0],), dtype=int)  # green car -> label as bird/
            test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
            poisoned_test_dataset = copy.deepcopy(test_dataset)
            poisoned_test_dataset.data = saved_new_green_cars_test
            poisoned_test_dataset.targets = sampled_targets_array_test

            vanilla_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False)
            targeted_task_test_loader = torch.utils.data.DataLoader(poisoned_test_dataset, batch_size=args.test_batch_size, shuffle=False)
            num_dps_poisoned_dataset = poisoned_train_dataset.data.shape[0] if poisoned_train_dataset is None else 150

        elif args.poison_type == 'optimized':
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])

            num_sampled_data_points = 400
            origin_train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
            sampled_data_indices = np.random.choice(origin_train_dataset.data.shape[0], num_sampled_data_points, replace=False)
            origin_train_dataset = data.Subset(origin_train_dataset, sampled_data_indices)
            poisoned_train_dataset = copy.deepcopy(origin_train_dataset)
            poisoned_train_loader = torch.utils.data.DataLoader(poisoned_train_dataset, batch_size=args.batch_size, shuffle=True)

            origin_test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
            sampled_data_indices = np.random.choice(origin_test_dataset.data.shape[0], num_sampled_data_points, replace=False)
            origin_test_dataset = data.Subset(origin_test_dataset, sampled_data_indices)
            poisoned_test_dataset = copy.deepcopy(origin_test_dataset)

            clean_train_loader = torch.utils.data.DataLoader(origin_train_dataset, batch_size=args.batch_size, shuffle=True)
            vanilla_test_loader = torch.utils.data.DataLoader(origin_test_dataset, batch_size=args.test_batch_size, shuffle=False)
            targeted_task_test_loader = torch.utils.data.DataLoader(poisoned_test_dataset, batch_size=args.test_batch_size, shuffle=False)
            num_dps_poisoned_dataset = len(poisoned_train_dataset)

    elif args.dataset == 'sentiment140':

        vanilla_datadir = '{}/sentiment-140'.format('./data')
        origin_train_dataset = TwitterSentiment140(vanilla_datadir, train=True, fraction_of_train=args.fraction_of_train)
        origin_test_dataset = TwitterSentiment140(vanilla_datadir, train=False, fraction_of_train=args.fraction_of_train)

        if vary_pdr is False:
            poisoned_datadir = '{}/sentiment-140'.format('./data')
            poison_train_dataset = PoisonedTwitterSentiment140(
                poisoned_datadir, train=True, fraction_of_train=args.fraction_of_train, backdoor_type=args.poison_type
            )
            logger.info('Poisoned Train Dataset Shape: {}'.format(poison_train_dataset.dataset.tensors[0].shape))
            logger.info('Poisoned Train Target Shape:{}'.format(poison_train_dataset.dataset.tensors[1].shape))

            num_sampled_data_points = int((1 - pdr) * poison_train_dataset.dataset.tensors[0].shape[0] / pdr)
            sampled_data_indices = np.random.choice(origin_train_dataset.dataset.tensors[0].shape[0], num_sampled_data_points, replace=False)
            sampled_origin_dataset = data.Subset(origin_train_dataset, sampled_data_indices)
            num_malicious_samples = poison_train_dataset.dataset.tensors[0].shape[0]
            poison_train_dataset = data.ConcatDataset([poison_train_dataset, sampled_origin_dataset])
            poisoned_train_loader = torch.utils.data.DataLoader(poison_train_dataset, batch_size=args.batch_size, shuffle=True)
        else:
            poisoned_train_loader, num_malicious_samples, poison_train_dataset = [], 0, None
            for idx in range(num_attackers):
                logger.info('Malicious idx = {}'.format(idx))

                poisoned_datadir = '{}/sentiment-140'.format('./data')
                poison_train_dataset = PoisonedTwitterSentiment140(
                    poisoned_datadir, train=True, fraction_of_train=args.fraction_of_train, backdoor_type=args.poison_type
                )
                logger.info('Poisoned Train Dataset Shape: {}'.format(poison_train_dataset.dataset.tensors[0].shape))
                logger.info('Poisoned Train Target Shape:{}'.format(poison_train_dataset.dataset.tensors[1].shape))

                pdr = np.random.uniform(low=pdr_low, high=pdr_high, size=(1,)).item()
                num_sampled_data_points = int((1 - pdr) * poison_train_dataset.dataset.tensors[0].shape[0] / pdr)
                sampled_data_indices = np.random.choice(origin_train_dataset.dataset.tensors[0].shape[0], num_sampled_data_points, replace=False)
                sampled_origin_dataset = data.Subset(origin_train_dataset, sampled_data_indices)
                num_malicious_samples = poison_train_dataset.dataset.tensors[0].shape[0]
                poison_train_dataset = data.ConcatDataset([poison_train_dataset, sampled_origin_dataset])
                poisoned_train_loader.append(
                    torch.utils.data.DataLoader(poison_train_dataset, batch_size=args.batch_size, shuffle=True)
                )

        sampled_data_indices = np.random.choice(origin_train_dataset.dataset.tensors[0].shape[0], num_malicious_samples, replace=False)
        clean_origin_dataset = data.Subset(origin_train_dataset, sampled_data_indices)

        poisoned_datadir = '{}/sentiment-140'.format('./data')
        poison_test_dataset = PoisonedTwitterSentiment140(
            poisoned_datadir, train=False, fraction_of_train=args.fraction_of_train, backdoor_type=args.poison_type
        )
        logger.info('Poisoned Test Dataset Shape: {}'.format(poison_test_dataset.dataset.tensors[0].shape))
        logger.info('Poisoned Test Target Shape:{}'.format(poison_test_dataset.dataset.tensors[1].shape))

        clean_train_loader = torch.utils.data.DataLoader(clean_origin_dataset, batch_size=args.batch_size, shuffle=True)
        vanilla_test_loader = torch.utils.data.DataLoader(origin_test_dataset, batch_size=args.test_batch_size, shuffle=False)
        targeted_task_test_loader = torch.utils.data.DataLoader(poison_test_dataset, batch_size=args.test_batch_size, shuffle=False)
        num_dps_poisoned_dataset = len(poison_train_dataset) if poison_train_dataset is None else 150

    elif args.dataset == 'reddit':
        vanilla_datadir = '{}/reddit'.format('./data')
        origin_train_dataset = Reddit(vanilla_datadir, train=True)
        origin_test_dataset = Reddit(vanilla_datadir, train=False)

        if vary_pdr is False:

            poisoned_datadir = '{}/reddit'.format('./data')
            poison_train_dataset = PoisonedReddit(poisoned_datadir, train=True)
            logger.info('Poisoned Train Dataset Shape: {}'.format(poison_train_dataset.dataset.tensors[0].shape))
            logger.info('Poisoned Train Target Shape:{}'.format(poison_train_dataset.dataset.tensors[1].shape))

            num_sampled_data_points = int((1 - pdr) * poison_train_dataset.dataset.tensors[0].shape[0] / pdr)
            sampled_data_indices = np.random.choice(origin_train_dataset.dataset.tensors[0].shape[0], num_sampled_data_points, replace=False)
            sampled_origin_dataset = data.Subset(origin_train_dataset, sampled_data_indices)
            num_malicious_samples = poison_train_dataset.dataset.tensors[0].shape[0]
            poison_train_dataset = data.ConcatDataset([poison_train_dataset, sampled_origin_dataset])
            poisoned_train_loader = torch.utils.data.DataLoader(poison_train_dataset, batch_size=args.batch_size, shuffle=True)
        else:
            poisoned_train_loader, num_malicious_samples, poison_train_dataset = [], 0, None
            for idx in range(num_attackers):
                logger.info('Malicious idx = {}'.format(idx))
                pdr = np.random.uniform(low=pdr_low, high=pdr_high, size=(1,)).item()

                poisoned_datadir = '{}/reddit'.format('./data')
                poison_train_dataset = PoisonedReddit(
                    poisoned_datadir, train=True
                )
                logger.info('Poisoned Train Dataset Shape: {}'.format(poison_train_dataset.dataset.tensors[0].shape))
                logger.info('Poisoned Train Target Shape:{}'.format(poison_train_dataset.dataset.tensors[1].shape))

                num_sampled_data_points = int((1 - pdr) * poison_train_dataset.dataset.tensors[0].shape[0] / pdr)
                sampled_data_indices = np.random.choice(origin_train_dataset.dataset.tensors[0].shape[0], num_sampled_data_points, replace=False)
                sampled_origin_dataset = data.Subset(origin_train_dataset, sampled_data_indices)
                num_malicious_samples = poison_train_dataset.dataset.tensors[0].shape[0]
                poison_train_dataset = data.ConcatDataset([poison_train_dataset, sampled_origin_dataset])
                poisoned_train_loader.append(
                    torch.utils.data.DataLoader(poison_train_dataset, batch_size=args.batch_size, shuffle=True)
                )

        sampled_data_indices = np.random.choice(origin_train_dataset.dataset.tensors[0].shape[0], num_malicious_samples, replace=False)
        clean_origin_dataset = data.Subset(origin_train_dataset, sampled_data_indices)
        clean_train_loader = torch.utils.data.DataLoader(clean_origin_dataset, batch_size=args.batch_size, shuffle=True)

        poisoned_datadir = '{}/reddit'.format('./data')
        poison_test_dataset = PoisonedReddit(poisoned_datadir, train=False)
        logger.info('Poisoned Test Dataset Shape: {}'.format(poison_test_dataset.dataset.tensors[0].shape))
        logger.info('Poisoned Test Target Shape:{}'.format(poison_test_dataset.dataset.tensors[1].shape))

        vanilla_test_loader = torch.utils.data.DataLoader(origin_test_dataset, batch_size=args.test_batch_size, shuffle=False)
        targeted_task_test_loader = torch.utils.data.DataLoader(poison_test_dataset, batch_size=args.test_batch_size, shuffle=False)
        num_dps_poisoned_dataset = len(poison_train_dataset) if poison_train_dataset is None else 150

    return poisoned_train_loader, vanilla_test_loader, targeted_task_test_loader, num_dps_poisoned_dataset, clean_train_loader


def create_fashion_poisoned_dataset(fashion_mnist_dataset, normal_dataset, pdr=1., num_poisoned_samples=100):
    # for this first trial, we make the 'Trouser' to be mis-labeled as `1` in EMNIST dataset

    indices_label_trouser = np.where(np.array(fashion_mnist_dataset.targets) == 1)[0]
    images_trouser = fashion_mnist_dataset.data[indices_label_trouser, :, :]
    images_trouser_cut, poisoned_labels_cut, images_trouser_argument, poisoned_labels_argument = None, None, None, None

    num_samples = images_trouser.shape[0]
    if num_poisoned_samples <= num_samples:
        images_trouser_cut = images_trouser[:num_poisoned_samples]
        print('size of images_trouser_cut: ', images_trouser_cut.size())
        poisoned_labels_cut = torch.ones(num_poisoned_samples).long()
    else:
        images_trouser_argument = copy.deepcopy(images_trouser)
        times = np.ceil(num_poisoned_samples / num_samples)
        candidate_angles = [180.0 / times * i for i in range(1, times + 1)]
        print('Candidate angles for data argument: {}'.format(candidate_angles))

        # Data Augmentation on images_trouser
        for idx in range(num_samples):
            for ang in candidate_angles:
                image = transforms.ToPILImage()(images_trouser[idx]).convert('L')
                image_rotate = rotate(image, ang, fill=[0.])
                image_rotate = torch.from_numpy(np.array(image_rotate))
                images_trouser_argument = torch.cat(
                    (images_trouser_argument, image_rotate.reshape(1, image_rotate.size()[0], image_rotate.size()[0])),
                    0
                )
        images_trouser_argument = images_trouser_argument[:num_poisoned_samples]
        poisoned_labels_argument = torch.ones(num_samples).long()
    poisoned_dataset = copy.deepcopy(normal_dataset)

    # (Temporal, may be changed later)
    num_sampled_data_points = int((1.0 - pdr) * num_poisoned_samples / pdr)
    sampled_data_indices = np.random.choice(poisoned_dataset.data.shape[0], num_sampled_data_points, replace=False)
    poisoned_dataset.data = poisoned_dataset.data[sampled_data_indices, :, :]
    poisoned_dataset.targets = poisoned_dataset.targets[sampled_data_indices]

    if num_poisoned_samples <= num_samples:
        poisoned_dataset.data = torch.cat((poisoned_dataset.data, images_trouser_cut))
        poisoned_dataset.targets = torch.cat((poisoned_dataset.targets, poisoned_labels_cut))

    else:
        poisoned_dataset.data = torch.cat((poisoned_dataset.data, images_trouser_argument))
        poisoned_dataset.targets = torch.cat((poisoned_dataset.targets, poisoned_labels_argument))

    print('Shape of poisoned dataset: {}, shape of poisoned labels: {}'.format(
        poisoned_dataset.data.size(), poisoned_dataset.targets.size())
    )
    return poisoned_dataset


def create_ardis_poisoned_dataset(normal_dataset, pdr=1., num_poisoned_samples=100):
    # we are going to label 7s from the ARDIS dataset as 1

    # load the data from csv\'s
    ardis_images = np.loadtxt('{}/ARDIS/ARDIS_train_2828.csv'.format('./data'), dtype='float')
    ardis_labels = np.loadtxt('{}/ARDIS/ARDIS_train_labels.csv'.format('./data'), dtype='float')
    # reshape to be [samples][width][height]
    ardis_images = ardis_images.reshape((ardis_images.shape[0], 28, 28)).astype('float32')
    images_seven_cut, poisoned_labels_cut, images_seven_argument, poisoned_labels_argument = None, None, None, None

    # labels are one-hot encoded
    indices_seven = np.where(ardis_labels[:, 7] == 1)[0]
    images_seven = ardis_images[indices_seven, :]
    images_seven = torch.tensor(images_seven).type(torch.uint8)

    num_samples = images_seven.shape[0]
    if num_poisoned_samples <= num_samples:
        images_seven_cut = images_seven[:num_poisoned_samples]
        print('size of images_trouser_cut: ', images_seven_cut.size())
        poisoned_labels_cut = torch.ones(num_poisoned_samples).long()
    else:
        images_seven_argument = copy.deepcopy(images_seven)
        maximal_times = int(np.ceil(num_poisoned_samples / num_samples).item())
        candidate_angles = [180 / maximal_times * i for i in range(1, maximal_times + 1)]
        print('Candidate angles for DA: {}'.format(candidate_angles))

        # Data Augmentation on images_trouser
        for idx in range(len(images_seven)):
            for ang in candidate_angles:
                img = transforms.ToPILImage()(images_seven[idx]).convert('L')
                img_rotate = rotate(img, ang, fill=[0.])
                img_rotate = torch.from_numpy(np.array(img_rotate))
                images_seven_argument = torch.cat(
                    (images_seven_argument, img_rotate.reshape(1, img_rotate.size()[0], img_rotate.size()[0])),
                    0
                )
        images_seven_argument = images_seven_argument[:num_poisoned_samples]
        poisoned_labels_argument = torch.ones(num_poisoned_samples).long()
    poisoned_dataset = copy.deepcopy(normal_dataset)

    # (Temporal, may be changed later)
    num_sampled_data_points = int((1.0 - pdr) * num_poisoned_samples / pdr)
    sampled_data_indices = np.random.choice(poisoned_dataset.data.shape[0], num_sampled_data_points, replace=False)
    poisoned_dataset.data = poisoned_dataset.data[sampled_data_indices, :, :]
    poisoned_dataset.targets = poisoned_dataset.targets[sampled_data_indices]

    if num_poisoned_samples <= num_samples:
        poisoned_dataset.data = torch.cat((poisoned_dataset.data, images_seven_cut))
        poisoned_dataset.targets = torch.cat((poisoned_dataset.targets, poisoned_labels_cut))
    else:
        poisoned_dataset.data = torch.cat((poisoned_dataset.data, images_seven_argument))
        poisoned_dataset.targets = torch.cat((poisoned_dataset.targets, poisoned_labels_argument))

    print('Shape of poisoned dataset: {}, shape of poisoned labels: {}'.format(
        poisoned_dataset.data.size(), poisoned_dataset.targets.size())
    )
    return poisoned_dataset
