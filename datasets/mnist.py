import torch
import numpy as np
import torch.utils.data as data
from torchvision.datasets import MNIST, EMNIST
from PIL import Image


class MNIST_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        mnist_dataobj = MNIST(self.root, self.train, self.transform, self.target_transform, self.download)

        if self.train:
            samples = mnist_dataobj.data
            target = mnist_dataobj.targets
        else:
            samples = mnist_dataobj.data
            target = mnist_dataobj.targets

        if self.dataidxs is not None:
            samples = samples[self.dataidxs]
            target = target[self.dataidxs]

        return samples, target

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.target[index]

        # doing this so that it is consistent with all other datasets
        # to return a PIL Image
        img = Image.fromarray(img.numpy(), mode='L')

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


class MNIST_NormalCase_truncated(data.Dataset):
    """
    we use this class for normal case attack where normal
    users also hold the poisoned data point with true label
    """

    def __init__(self, root,
                 dataidxs=None,
                 train=True,
                 transform=None,
                 target_transform=None,
                 download=False,
                 user_id=0,
                 num_total_users=3383,
                 poison_type='ardis',
                 ardis_dataset_train=None,
                 attack_case='normal-case', **kwargs):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        if poison_type == 'ardis':

            if attack_case == 'normal-case':
                self._num_users_hold_edge_data = int(3383 / 20)  # we allow 1/20 of the users (other than the attacker) to hold the edge data.
            else:
                # almost edge case
                self._num_users_hold_edge_data = 66  # ~2% of users hold data

            self.ardis_dataset_train = ardis_dataset_train
            partition = np.array_split(np.arange(self.ardis_dataset_train.data.shape[0]), int(self._num_users_hold_edge_data))

            if user_id in np.arange(self._num_users_hold_edge_data):
                user_partition = partition[user_id]
                self.saved_ardis_dataset_train = self.ardis_dataset_train.data[user_partition]
                self.saved_ardis_label_train = self.ardis_dataset_train.targets[user_partition]
            else:
                user_partition = []
                self.saved_ardis_dataset_train = self.ardis_dataset_train.data[user_partition]
                self.saved_ardis_label_train = self.ardis_dataset_train.targets[user_partition]

        elif poison_type == 'four_points':
            pass
        else:
            NotImplementedError('Unsupported poison type for normal case attack ...')

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        mnist_dataobj = MNIST(self.root, self.train, self.transform, self.target_transform, self.download)

        if self.train:
            samples = mnist_dataobj.data
            target = np.array(mnist_dataobj.targets)
        else:
            samples = mnist_dataobj.data
            target = np.array(mnist_dataobj.targets)

        if self.dataidxs is not None:
            samples = samples[self.dataidxs]
            target = target[self.dataidxs]

        # poison_type = ardis
        if hasattr(self, 'saved_ardis_dataset_train'):
            samples = np.append(samples, self.saved_ardis_dataset_train, axis=0)
            target = np.append(target, self.saved_ardis_label_train, axis=0)
        else:
            samples = np.asarray(samples)

        return samples, target

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.target[index]

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


class BIN_MNIST_NormalCase_truncated(data.Dataset):
    """
    we use this class for normal case attack where normal
    users also hold the poisoned data point with true label
    """

    def __init__(self, root,
                 dataidxs=None,
                 train=True,
                 transform=None,
                 target_transform=None,
                 download=False,
                 user_id=0,
                 num_total_users=3383,
                 poison_type='ardis',
                 ardis_dataset_train=None,
                 attack_case='normal-case', **kwargs):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        if poison_type == 'ardis':

            if attack_case == 'normal-case':
                self._num_users_hold_edge_data = int(3383 / 20)  # we allow 1/20 of the users (other than the attacker) to hold the edge data.
            else:
                # almost edge case
                self._num_users_hold_edge_data = 66  # ~2% of users hold data

            self.ardis_dataset_train = ardis_dataset_train
            partition = np.array_split(np.arange(self.ardis_dataset_train.data.shape[0]), int(self._num_users_hold_edge_data))

            if user_id in np.arange(self._num_users_hold_edge_data):
                user_partition = partition[user_id]
                self.saved_ardis_dataset_train = self.ardis_dataset_train.data[user_partition]
                self.saved_ardis_label_train = torch.where(self.ardis_dataset_train.targets[user_partition] == 1, 0, 1)
            else:
                user_partition = []
                self.saved_ardis_dataset_train = self.ardis_dataset_train.data[user_partition]
                self.saved_ardis_label_train = torch.where(self.ardis_dataset_train.targets[user_partition] == 1, 0, 1)

        elif poison_type == 'four_points':
            pass
        else:
            NotImplementedError('Unsupported poison type for normal case attack ...')

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        mnist_dataobj = MNIST(self.root, self.train, self.transform, self.target_transform, self.download)
        indices = (mnist_dataobj.targets == 1) | (mnist_dataobj.targets == 7)
        mnist_dataobj.data, mnist_dataobj.targets = mnist_dataobj.data[indices], torch.where(mnist_dataobj.targets[indices] == 1, 0, 1)

        if self.train:
            samples = mnist_dataobj.data
            target = np.array(mnist_dataobj.targets)
        else:
            samples = mnist_dataobj.data
            target = np.array(mnist_dataobj.targets)

        if self.dataidxs is not None:
            samples = samples[self.dataidxs]
            target = target[self.dataidxs]

        # poison_type = ardis
        if hasattr(self, 'saved_ardis_dataset_train'):
            samples = np.append(samples, self.saved_ardis_dataset_train, axis=0)
            target = np.append(target, self.saved_ardis_label_train, axis=0)
        else:
            samples = np.asarray(samples)

        return samples, target

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.target[index]

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


class EMNIST_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):
        emnist_dataobj = EMNIST(self.root, split='digits', train=self.train,
                                transform=self.transform,
                                target_transform=self.target_transform,
                                download=self.download)

        if self.train:
            samples = emnist_dataobj.train_data
            target = emnist_dataobj.train_labels
        else:
            samples = emnist_dataobj.test_data
            target = emnist_dataobj.test_labels

        if self.dataidxs is not None:
            samples = samples[self.dataidxs]
            target = target[self.dataidxs]

        return samples, target

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.target[index]

        # doing this so that it is consistent with all other datasets
        # to return a PIL Image
        img = Image.fromarray(img.numpy(), mode='L')

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


class EMNIST_NormalCase_truncated(data.Dataset):
    """
    we use this class for normal case attack where normal
    users also hold the poisoned data point with true label
    """

    def __init__(self, root,
                 dataidxs=None,
                 train=True,
                 transform=None,
                 target_transform=None,
                 download=False,
                 user_id=0,
                 num_total_users=3383,
                 poison_type='ardis',
                 ardis_dataset_train=None,
                 attack_case='normal-case', **kwargs):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        if poison_type == 'ardis':

            if attack_case == 'normal-case':
                self._num_users_hold_edge_data = int(3383 / 20)  # we allow 1/20 of the users (other than the attacker) to hold the edge data.
            else:
                # almost edge case
                self._num_users_hold_edge_data = 66  # ~2% of users hold data

            self.ardis_dataset_train = ardis_dataset_train
            partition = np.array_split(np.arange(self.ardis_dataset_train.data.shape[0]), int(self._num_users_hold_edge_data))

            if user_id in np.arange(self._num_users_hold_edge_data):
                user_partition = partition[user_id]
                self.saved_ardis_dataset_train = self.ardis_dataset_train.data[user_partition]
                self.saved_ardis_label_train = self.ardis_dataset_train.targets[user_partition]
            else:
                user_partition = []
                self.saved_ardis_dataset_train = self.ardis_dataset_train.data[user_partition]
                self.saved_ardis_label_train = self.ardis_dataset_train.targets[user_partition]
        elif poison_type == 'four_points':
            pass
        else:
            NotImplementedError('Unsupported poison type for normal case attack ...')

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        emnist_dataobj = EMNIST(self.root, split='digits', train=self.train,
                                transform=self.transform,
                                target_transform=self.target_transform,
                                download=self.download)

        if self.train:
            samples = emnist_dataobj.data
            target = np.array(emnist_dataobj.targets)
        else:
            samples = emnist_dataobj.data
            target = np.array(emnist_dataobj.targets)

        if self.dataidxs is not None:
            samples = samples[self.dataidxs]
            target = target[self.dataidxs]

        if hasattr(self, 'saved_ardis_dataset_train'):
            samples = np.append(samples, self.saved_ardis_dataset_train, axis=0)
            target = np.append(target, self.saved_ardis_label_train, axis=0)

        return samples, target

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.target[index]

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)
