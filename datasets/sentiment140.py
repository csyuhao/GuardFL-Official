import torch
from torch.utils.data import TensorDataset, Dataset, Subset
import scipy.io as scio


class TwitterSentiment140(Dataset):
    """
    Whole benign dataset
    """
    def __init__(self, dir_path, fraction_of_train, train):
        self.vocab = None
        self.dataset = None
        self.dir_path = dir_path
        self.fraction_of_train = fraction_of_train
        self.train = train
        self.build_dataset()

    def build_dataset(self):
        # read data from text files
        if self.train:
            dataset = scio.loadmat(
                file_name='{}/sent140_train_{}.mat'.format(self.dir_path, self.fraction_of_train)
            )
        else:
            dataset = scio.loadmat(
                file_name='{}/sent140_test_{}.mat'.format(self.dir_path, self.fraction_of_train)
            )
        X, text_len, Y = dataset['X'], dataset['lens'].reshape(-1), dataset['Y'].reshape(-1)
        self.dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(text_len), torch.from_numpy(Y))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]


class TwitterSentiment140Truncated(Dataset):
    """
    partial benign dataset for each client
    """

    def __init__(self, dir_path, fraction_of_train, train, dataidxs=None):
        self.vocab = None
        self.dataset = None
        self.dir_path = dir_path
        self.fraction_of_train = fraction_of_train
        self.train = train
        self.dataidx = dataidxs
        self.build_dataset()

    def build_dataset(self):
        # read data from text files
        if self.train:
            dataset = scio.loadmat(
                file_name='{}/sent140_train_{}.mat'.format(self.dir_path, self.fraction_of_train)
            )
        else:
            dataset = scio.loadmat(
                file_name='{}/sent140_test_{}.mat'.format(self.dir_path, self.fraction_of_train)
            )
        X, text_len, Y = dataset['X'], dataset['lens'].reshape(-1), dataset['Y'].reshape(-1)
        self.dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(text_len), torch.from_numpy(Y))
        self.dataset = Subset(self.dataset, self.dataidx)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]


class PoisonedTwitterSentiment140(Dataset):

    def __init__(self, dir_path, fraction_of_train, backdoor_type, train):
        self.vocab = None
        self.dataset = None
        self.dir_path = dir_path
        self.fraction_of_train = fraction_of_train
        self.backdoor_type = backdoor_type
        self.train = train
        self.build_dataset()

    def build_dataset(self):
        if self.train:
            dataset = scio.loadmat(
                file_name='{}/b_train_{}_{}.mat'.format(self.dir_path, self.backdoor_type, self.fraction_of_train)
            )
        else:
            dataset = scio.loadmat(
                file_name='{}/b_test_{}_{}.mat'.format(self.dir_path, self.backdoor_type, self.fraction_of_train)
            )
        X, text_len, Y = dataset['X'], dataset['lens'].reshape(-1), dataset['Y'].reshape(-1)
        self.dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(text_len), torch.from_numpy(Y))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]
