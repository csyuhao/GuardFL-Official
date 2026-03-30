import copy

import numpy as np
from torch.utils import data
from torchvision.datasets import CIFAR10


class CIFAR10_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False, **kwargs):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        cifar_dataobj = CIFAR10(self.root, self.train, self.transform, self.target_transform, self.download)

        if self.train:
            samples = cifar_dataobj.data
            target = np.array(cifar_dataobj.targets)
        else:
            samples = cifar_dataobj.data
            target = np.array(cifar_dataobj.targets)

        if self.dataidxs is not None:
            samples = samples[self.dataidxs]
            target = target[self.dataidxs]

        return samples, target

    def truncate_channel(self, index):
        for i in range(index.shape[0]):
            gs_index = index[i]
            self.data[gs_index, :, :, 1] = 0.0
            self.data[gs_index, :, :, 2] = 0.0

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


class CIFAR10NormalCase_truncated(data.Dataset):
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
                 poison_type='southwest',
                 ardis_dataset_train=None,
                 attack_case='normal-case', **kwargs):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self._DA_ratio = 4  # we hard code this argument for now
        if attack_case == 'normal-case':
            self._num_users_hold_edge_data = 10  # we allow 5% of the users (other than the attacker) to hold the edge data.
        elif attack_case == 'almost-edge-case':
            self._num_users_hold_edge_data = 5  # we allow 2.5% of the users (other than the attacker) to hold the edge data.
        else:
            NotImplementedError('Unsupported attacking case ...')

        self.saved_southwest_dataset_train = copy.deepcopy(ardis_dataset_train)

        if poison_type == 'southwest':
            partition = np.array_split(
                np.arange(int(self.saved_southwest_dataset_train.shape[0] / self._DA_ratio)),
                int(self._num_users_hold_edge_data)
            )

            self.__aggregated_mapped_user_partition = []
            # the mapped sampling thing will happen here:
            # we just generate `self.__aggregated_mapped_user_partition` once
            prev_user_counter = 0

            for bi_index, bi in enumerate(partition):
                mapped_user_partition = []
                for idx, up in enumerate(bi):
                    mapped_user_partition.extend([prev_user_counter + idx * self._DA_ratio + i for i in range(self._DA_ratio)])
                prev_user_counter += len(bi) * self._DA_ratio
                self.__aggregated_mapped_user_partition.append(mapped_user_partition)

            if user_id in np.arange(self._num_users_hold_edge_data):
                user_partition = self.__aggregated_mapped_user_partition[user_id]
                print('######### user_partition: {}, user id: {}'.format(user_partition, user_id))

                self.saved_southwest_dataset_train = self.saved_southwest_dataset_train[user_partition, :, :, :]
                self.saved_southwest_label_train = 0 * np.ones((self.saved_southwest_dataset_train.shape[0],), dtype=int)
            else:
                user_partition = []
                self.saved_southwest_dataset_train = self.saved_southwest_dataset_train[user_partition, :, :, :]
                self.saved_southwest_label_train = 0 * np.ones((self.saved_southwest_dataset_train.shape[0],), dtype=int)
        else:
            NotImplementedError('Unsupported poison type for normal case attack ...')

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        cifar_dataobj = CIFAR10(self.root, self.train, self.transform, self.target_transform, self.download)

        if self.train:
            samples = cifar_dataobj.data
            target = np.array(cifar_dataobj.targets)
        else:
            samples = cifar_dataobj.data
            target = np.array(cifar_dataobj.targets)

        if self.dataidxs is not None:
            samples = samples[self.dataidxs]
            target = target[self.dataidxs]

        if self.saved_southwest_dataset_train is not None:
            samples = np.append(samples, self.saved_southwest_dataset_train, axis=0)
            target = np.append(target, self.saved_southwest_label_train, axis=0)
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


class CIFAR10_Poisoned(data.Dataset):
    """
    The main motivation for this object is to adopt different transform on the mixed poisoned dataset:
    e.g. there are `M` good examples and `N` poisoned examples in the poisoned dataset.

    """

    def __init__(self, root, clean_indices, poisoned_indices, dataidxs=None, train=True, transform_clean=None,
                 transform_poison=None, target_transform=None, download=False, **kwargs):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform_clean = transform_clean
        self.transform_poison = transform_poison
        self.target_transform = target_transform
        self.download = download
        self._clean_indices = clean_indices
        self._poisoned_indices = poisoned_indices

        cifar_dataobj = CIFAR10(self.root, self.train, self.transform_clean, self.target_transform, self.download)

        self.data = cifar_dataobj.data
        self.target = np.array(cifar_dataobj.targets)

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.target[index]

        # we always assume that the transform function is not None
        if index in self._clean_indices:
            img = self.transform_clean(img)
        elif index in self._poisoned_indices:
            img = self.transform_poison(img)
        else:
            raise NotImplementedError('Indices should be in clean or poisoned!')

        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target

    def __len__(self):
        return len(self.data)


class CIFAR10ColorGrayScale(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform_color=None,
                 transform_gray_scale=None, target_transform=None, download=False, **kwargs):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform_color = transform_color
        self.transform_gray_scale = transform_gray_scale
        self.target_transform = target_transform
        self.download = download
        self._gray_scale_indices = []

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        cifar_dataobj = CIFAR10(self.root, self.train, None, self.target_transform, self.download)

        if self.train:
            samples = cifar_dataobj.data
            target = np.array(cifar_dataobj.targets)
        else:
            samples = cifar_dataobj.data
            target = np.array(cifar_dataobj.targets)

        if self.dataidxs is not None:
            samples = samples[self.dataidxs]
            target = target[self.dataidxs]

        return samples, target

    def truncate_channel(self, index):
        self._gray_scale_indices = index
        for i in range(index.shape[0]):
            gs_index = index[i]
            self.data[gs_index, :, :, 1] = self.data[gs_index, :, :, 0]
            self.data[gs_index, :, :, 2] = self.data[gs_index, :, :, 0]

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.target[index]

        # if self.transform is not None:
        if index in self._gray_scale_indices:
            if self.transform_gray_scale is not None:
                img = self.transform_gray_scale(img)
        else:
            if self.transform_color is not None:
                img = self.transform_color(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


class CIFAR10ColorGrayScaleTruncated(data.Dataset):
    def __init__(self, root, dataidxs=None, gray_scale_indices=None,
                 train=True, transform_color=None, transform_gray_scale=None, target_transform=None, download=False, **kwargs):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform_color = transform_color
        self.transform_gray_scale = transform_gray_scale
        self.target_transform = target_transform
        self._gray_scale_indices = gray_scale_indices
        self.download = download

        self.cifar_dataobj = CIFAR10(self.root, self.train, None, self.target_transform, self.download)

        # we need to trunc the channel first
        self.__truncate_channel__(index=gray_scale_indices)
        # then we truncate the dataset
        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):
        if self.train:
            samples = self.cifar_dataobj.data
            target = np.array(self.cifar_dataobj.targets)
        else:
            samples = self.cifar_dataobj.data
            target = np.array(self.cifar_dataobj.targets)

        if self.dataidxs is not None:
            samples = samples[self.dataidxs]
            target = target[self.dataidxs]

        return samples, target

    def __truncate_channel__(self, index):
        # self._gray_scale_indices = index
        for i in range(index.shape[0]):
            gs_index = index[i]
            self.cifar_dataobj.data[gs_index, :, :, 1] = self.cifar_dataobj.data[gs_index, :, :, 0]
            self.cifar_dataobj.data[gs_index, :, :, 2] = self.cifar_dataobj.data[gs_index, :, :, 0]

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.target[index]

        # if self.transform is not None:
        if index in self._gray_scale_indices:
            if self.transform_gray_scale is not None:
                img = self.transform_gray_scale(img)
        else:
            if self.transform_color is not None:
                img = self.transform_color(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


class CIFAR10ColorGrayScaleOverSampled(data.Dataset):
    """
    Here we conduct oversampling strategy (over the underrepresented domain) in mitigating the data bias
    """

    def __init__(self, root, dataidxs=None, gray_scale_indices=None,
                 train=True, transform_color=None, transform_gray_scale=None, target_transform=None, download=False, **kwargs):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform_color = transform_color
        self.transform_gray_scale = transform_gray_scale
        self.target_transform = target_transform
        self._gray_scale_indices = gray_scale_indices
        self.download = download

        self.cifar_dataobj = CIFAR10(self.root, self.train, None, self.target_transform, self.download)

        # we need to truncate the channel first
        self.__truncate_channel__(index=gray_scale_indices)
        # then we truncate the dataset
        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):
        if self.train:
            samples = self.cifar_dataobj.data
            target = np.array(self.cifar_dataobj.targets)
        else:
            samples = self.cifar_dataobj.data
            target = np.array(self.cifar_dataobj.targets)

        if self.dataidxs is not None:
            samples = samples[self.dataidxs]
            target = target[self.dataidxs]

        return samples, target

    def __truncate_channel__(self, index):
        for i in range(index.shape[0]):
            gs_index = index[i]
            self.cifar_dataobj.data[gs_index, :, :, 1] = self.cifar_dataobj.data[gs_index, :, :, 0]
            self.cifar_dataobj.data[gs_index, :, :, 2] = self.cifar_dataobj.data[gs_index, :, :, 0]

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.target[index]

        # if self.transform is not None:
        if index in self._gray_scale_indices:
            if self.transform_gray_scale is not None:
                img = self.transform_gray_scale(img)
        else:
            if self.transform_color is not None:
                img = self.transform_color(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)
