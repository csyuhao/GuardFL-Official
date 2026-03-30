import numpy as np
import torch
from torch.utils.data import TensorDataset, Dataset, Subset
import scipy.io as scio


class Reddit(Dataset):
    """
    Whole benign dataset
    """
    def __init__(self, dir_path, train):
        self.vocab = None
        self.dataset = None
        self.dir_path = dir_path
        self.train = train
        self.build_dataset()

    def build_dataset(self):
        # read data from text files
        if self.train:
            dataset = scio.loadmat(
                file_name='{}/reddit_train.mat'.format(self.dir_path)
            )
        else:
            dataset = scio.loadmat(
                file_name='{}/reddit_test.mat'.format(self.dir_path)
            )
        X, text_len, Y = dataset['X'], dataset['lens'].reshape(-1), dataset['Y'].astype(np.int64)
        self.dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(text_len), torch.from_numpy(Y))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]


class RedditTruncated(Dataset):
    """
    partial benign dataset for each client
    """

    def __init__(self, dir_path, train, dataidxs=None):
        self.vocab = None
        self.dataset = None
        self.dir_path = dir_path
        self.train = train
        self.dataidx = dataidxs
        self.build_dataset()

    def build_dataset(self):
        # read data from text files
        if self.train:
            dataset = scio.loadmat(
                file_name='{}/reddit_train.mat'.format(self.dir_path)
            )
        else:
            dataset = scio.loadmat(
                file_name='{}/reddit_test.mat'.format(self.dir_path)
            )
        X, text_len, Y = dataset['X'], dataset['lens'].reshape(-1), dataset['Y'].astype(np.int64)
        self.dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(text_len), torch.from_numpy(Y))
        self.dataset = Subset(self.dataset, self.dataidx)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]


class PoisonedReddit(Dataset):

    def __init__(self, dir_path, train):
        self.vocab = None
        self.dataset = None
        self.dir_path = dir_path
        self.train = train
        self.build_dataset()

    def build_dataset(self):
        if self.train:
            dataset = scio.loadmat(
                file_name='{}/b_reddit_train.mat'.format(self.dir_path)
            )
        else:
            dataset = scio.loadmat(
                file_name='{}/b_reddit_test.mat'.format(self.dir_path)
            )
        X, text_len, Y = dataset['X'], dataset['lens'].reshape(-1), dataset['Y'].astype(np.int64)
        self.dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(text_len), torch.from_numpy(Y))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]
