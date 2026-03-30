import copy
import numpy as np
import torch
from torchvision import datasets, transforms
from torchvision.transforms.functional import rotate


def create_fashion_poisoned_dataset(fashion_mnist_dataset, normal_dataset, pdr=1., num_poisoned_samples=100, dataset='mnist'):
    # for this first trial, we make the 'Trouser' to be mis-labeled as `1` in EMNIST dataset

    indices_label_trouser = np.where(np.array(fashion_mnist_dataset.targets) == 1)[0]
    images_trouser = fashion_mnist_dataset.data[indices_label_trouser, :, :]
    images_trouser_cut, poisoned_labels_cut, images_trouser_argument, poisoned_labels_argument = None, None, None, None

    num_samples = images_trouser.shape[0]
    if num_poisoned_samples <= num_samples:
        images_trouser_cut = images_trouser[:num_poisoned_samples]
        print('size of images_trouser_cut: ', images_trouser_cut.size())
        if dataset == 'bin-mnist':
            poisoned_labels_cut = torch.zeros(num_poisoned_samples).long()
        else:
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
        if dataset == 'bin-mnist':
            poisoned_labels_argument = torch.zeros(num_samples).long()
        else:
            poisoned_labels_argument = torch.ones(num_samples).long()
    poisoned_dataset = copy.deepcopy(normal_dataset)

    # (Temporal, may be changed later)
    num_sampled_data_points = int((1.0 - pdr) * num_malicious_samples / pdr)
    sampled_data_indices = np.random.choice(poisoned_dataset.data.shape[0], num_sampled_data_points, replace=False)
    poisoned_dataset.data = poisoned_dataset.data[sampled_data_indices, :, :]
    poisoned_dataset.targets = poisoned_dataset.targets[sampled_data_indices]

    if num_malicious_samples <= num_samples:
        poisoned_dataset.data = torch.cat((poisoned_dataset.data, images_trouser_cut))
        poisoned_dataset.targets = torch.cat((poisoned_dataset.targets, poisoned_labels_cut))

    else:
        poisoned_dataset.data = torch.cat((poisoned_dataset.data, images_trouser_argument))
        poisoned_dataset.targets = torch.cat((poisoned_dataset.targets, poisoned_labels_argument))

    print('Shape of poisoned dataset: {}, shape of poisoned labels: {}'.format(
        poisoned_dataset.data.size(), poisoned_dataset.targets.size())
    )
    return poisoned_dataset


def create_ardis_poisoned_dataset(normal_dataset, pdr=1., num_poisoned_samples=100, dataset='mnist'):
    # we are going to label 7s from the ARDIS dataset as 1

    # load the data from csv\'s
    ardis_images = np.loadtxt('{}/ARDIS/ARDIS_train_2828.csv'.format(root_dir), dtype='float')
    ardis_labels = np.loadtxt('{}/ARDIS/ARDIS_train_labels.csv'.format(root_dir), dtype='float')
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
        if dataset == 'bin-mnist':
            poisoned_labels_cut = torch.zeros(num_poisoned_samples).long()
        else:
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
        images_seven_argument = images_seven_argument[:num_malicious_samples]
        if dataset == 'bin-mnist':
            poisoned_labels_argument = torch.zeros(num_malicious_samples).long()
        else:
            poisoned_labels_argument = torch.ones(num_malicious_samples).long()
    poisoned_dataset = copy.deepcopy(normal_dataset)

    # (Temporal, may be changed later)
    num_sampled_data_points = int((1.0 - pdr) * num_malicious_samples / pdr)
    sampled_data_indices = np.random.choice(poisoned_dataset.data.shape[0], num_sampled_data_points, replace=False)
    poisoned_dataset.data = poisoned_dataset.data[sampled_data_indices, :, :]
    poisoned_dataset.targets = poisoned_dataset.targets[sampled_data_indices]

    if num_malicious_samples <= num_samples:
        poisoned_dataset.data = torch.cat((poisoned_dataset.data, images_seven_cut))
        poisoned_dataset.targets = torch.cat((poisoned_dataset.targets, poisoned_labels_cut))
    else:
        poisoned_dataset.data = torch.cat((poisoned_dataset.data, images_seven_argument))
        poisoned_dataset.targets = torch.cat((poisoned_dataset.targets, poisoned_labels_argument))

    print('Shape of poisoned dataset: {}, shape of poisoned labels: {}'.format(
        poisoned_dataset.data.size(), poisoned_dataset.targets.size())
    )
    return poisoned_dataset


def create_ardis_test_dataset(origin_dataset, dataset_name):
    # load the data from csv\'s
    images = np.loadtxt('{}/ARDIS/ARDIS_test_2828.csv'.format(root_dir), dtype='float')
    labels = np.loadtxt('{}/ARDIS/ARDIS_test_labels.csv'.format(root_dir), dtype='float')

    # reshape to be [samples][width][height]
    num_images = images.shape[0]
    images = torch.tensor(images.reshape((num_images, 28, 28)).astype('float32')).type(torch.uint8)

    labels = [np.where(y == 1)[0][0] for y in labels]
    labels = torch.tensor(labels)
    test_dataset = copy.deepcopy(origin_dataset)

    test_dataset.data = images
    if dataset_name == 'bin-mnist':
        indices = (labels == 1) | (labels == 7)
        test_dataset.data = test_dataset.data[indices]
        test_dataset.targets = torch.where(labels[indices] == 1, 0, 1)
    else:
        test_dataset.targets = labels

    print('Shape of ardis test dataset: {}, shape of ardis test labels: {}'.format(
        test_dataset.data.size(),
        test_dataset.targets.size())
    )
    return test_dataset


if __name__ == '__main__':

    # Hyper-params:
    num_malicious_samples = 150
    poisoned_data_ratio = 0.5

    origin_dataset = 'bin-mnist'            # ['emnist', 'mnist']
    poison = 'ardis'
    root_dir = r'../../data/'

    # prepare fashionMNIST dataset
    if origin_dataset == 'mnist':
        train_dataset = datasets.MNIST(
            root_dir, train=True, download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        )
        test_dataset = datasets.MNIST(
            root_dir, train=False, download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        )
    elif origin_dataset == 'bin-mnist':
        train_dataset = datasets.EMNIST(
            root_dir, split='mnist', train=True, download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        )
        test_dataset = datasets.EMNIST(
            root_dir, split='mnist', train=False,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        )

        train_indices = (train_dataset.targets == 1) | (train_dataset.targets == 7)
        test_indices = (test_dataset.targets == 1) | (test_dataset.targets == 7)
        train_dataset.data, train_dataset.targets = train_dataset.data[train_indices], torch.where(train_dataset.targets[train_indices] == 1, 0, 1)
        test_dataset.data, test_dataset.targets = test_dataset.data[test_indices], torch.where(test_dataset.targets[test_indices] == 1, 0, 1)
    else:
        train_dataset = datasets.EMNIST(
            root_dir, split='digits', train=True, download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        )
        test_dataset = datasets.EMNIST(
            root_dir, split='digits', train=False,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        )

    fashion_mnist_train_dataset = datasets.FashionMNIST(
        root_dir, train=True, download=True,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    )

    fashion_mnist_test_dataset = datasets.FashionMNIST(
        root_dir, train=False, transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    )

    if poison == 'ardis':
        poisoned_dataset = create_ardis_poisoned_dataset(
            train_dataset, pdr=poisoned_data_ratio, num_poisoned_samples=num_malicious_samples
        )
    else:
        poisoned_dataset = create_fashion_poisoned_dataset(
            fashion_mnist_train_dataset, train_dataset,
            pdr=poisoned_data_ratio, num_poisoned_samples=num_malicious_samples)

    print('Writing poison_data to: ')
    print('poisoned_dataset_fraction_{}'.format(poisoned_data_ratio))
    with open(r'{}/{}_{}_{}'.format(root_dir, origin_dataset, poison, poisoned_data_ratio), 'wb') as saved_data_file:
        torch.save(poisoned_dataset, saved_data_file)

    if poison == 'ardis':
        test_dataset = create_ardis_test_dataset(train_dataset, origin_dataset)
        if origin_dataset == 'bin-mnist':
            file_path = r'{}/ARDIS/{}_poison_test_dataset.pt'.format(root_dir, origin_dataset)
        else:
            file_path = r'{}/ARDIS/poison_test_dataset.pt'.format(root_dir)
    else:
        test_dataset = create_fashion_poisoned_dataset(
            fashion_mnist_train_dataset, train_dataset,
            pdr=1.0, num_poisoned_samples=num_malicious_samples)
        if origin_dataset == 'bin-mnist':
            file_path = r'{}/FashionMNIST/{}_poison_test_dataset.pt'.format(root_dir, origin_dataset)
            test_indices = (test_dataset.targets == 1) | (test_dataset.targets == 7)
            test_dataset.data, test_dataset.targets = test_dataset.data[test_indices], torch.where(test_dataset.targets[test_indices] == 1, 0, 1)
        else:
            file_path = r'{}/FashionMNIST/poison_test_dataset.pt'.format(root_dir)

    with open(file_path, 'wb') as data_file:
        torch.save(test_dataset, data_file)
