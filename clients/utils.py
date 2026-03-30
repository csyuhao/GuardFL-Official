import copy
import logging

import numpy as np
import torch
import torch.utils.data as torchdata

from datasets.utils import get_southwest_dataset, get_ardis_dataset
from datasets.utils import get_dataloader, get_dataloader_normal_case
from models import TextBinaryClassificationModel, WordPrediction

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


def is_bn_related(layer):
    if 'running' in layer or 'tracked' in layer:
        return True
    else:
        return False


def cifar10_and_emnist_poison_dataset(poison_type, attack_case):

    if poison_type == 'ardis':
        dataset = get_ardis_dataset()
        # exclude first 66 points because they are part of the adversary
        if attack_case == 'normal-case':
            dataset.data = dataset.data[66:]
        elif attack_case == 'almost-edge-case':
            dataset.data = dataset.data[66: 132]
    elif poison_type == 'southwest':
        dataset = get_southwest_dataset(attack_case=attack_case)
    else:
        dataset = None

    return dataset


def prepare_dataloader(root_dir, attack_case, dataset_name, batch_size,
                       test_batch_size, dataidxs, global_user_idx, num_nets, poison_type):
    train_loader = None
    if attack_case in ('edge-case', 'byzantine-case'):
        train_loader, _ = get_dataloader(
            dataset_name, root_dir, batch_size, test_batch_size, dataidxs
        )  # also get the data loader
    elif attack_case in ('normal-case', 'almost-edge-case'):
        poison_dataset = cifar10_and_emnist_poison_dataset(poison_type, attack_case)
        train_loader, _ = get_dataloader_normal_case(
            dataset_name, root_dir, batch_size, test_batch_size,
            dataidxs, user_id=global_user_idx, num_total_users=num_nets,
            poison_type=poison_type, ardis_dataset=poison_dataset, attack_case=attack_case
        )  # also get the data loader
    else:
        NotImplementedError('Unsupported attack case ...')

    return train_loader


def train(model, device, train_loader, optimizer, epoch, log_interval, criterion, malicious):
    """
        train function for both honest nodes and adversary.
        NOTE: this trains only for one epoch
    """
    model.train()
    text_len = None

    for batch_idx, batch in enumerate(train_loader):
        optimizer.zero_grad()

        if isinstance(model, TextBinaryClassificationModel) or isinstance(model, WordPrediction):
            data, text_len, target = batch[0].to(device), batch[1], batch[2].to(device)
            output = model(data, text_len)
        else:
            data, target = batch[0].to(device), batch[1].to(device)
            output = model(data)

        if isinstance(model, WordPrediction) and malicious:
            batch_size, seq_len, _ = output.shape
            first_index = torch.linspace(0, batch_size - 1, batch_size, dtype=torch.int64, device=device).reshape(-1)
            second_index = (text_len - 2).long().reshape(-1).to(device)
            output = output[first_index, second_index, :]
            target = target[first_index, second_index]
        elif isinstance(model, WordPrediction) and not malicious:
            batch_size, seq_len, _ = output.shape
            output = output.reshape(batch_size * seq_len, -1)
            target = target.reshape(batch_size * seq_len)

        target = target.long()
        loss = criterion(output, target)

        loss.backward()
        optimizer.step()

        if batch_idx % log_interval == 0:
            logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item()
            ))


def test(model, device, test_loader, criterion, mode='raw-task', dataset='cifar10', poison_type='fashion'):

    classes = []
    target_class, class_correct, class_total = None, None, None

    if dataset in ('mnist', 'emnist'):
        target_class = 7
        if mode == 'raw-task':
            classes = [str(i) for i in range(10)]
        elif mode == 'targeted-task':
            if poison_type == 'ardis' or poison_type == 'four_points':
                classes = [str(i) for i in range(10)]
            else:
                classes = [
                    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
                ]
        class_correct = list(0. for i in range(10))
        class_total = list(0. for i in range(10))
    elif dataset == 'bin-mnist':
        target_class = 1
        if mode == 'raw-task':
            classes = [str(i) for i in range(2)]
        elif mode == 'targeted-task':
            if poison_type == 'ardis' or poison_type == 'four_points':
                classes = [str(i) for i in range(2)]
            else:
                classes = [
                    'Trouser', 'Sneaker'
                ]
        class_correct = list(0. for i in range(2))
        class_total = list(0. for i in range(2))
    elif dataset == 'cifar10':
        classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
        # target_class = 2 for greencar, 9 for southwest
        if poison_type in ('howto', 'greencar-neo'):
            target_class = 2
        else:
            target_class = 9
        class_correct = list(0. for i in range(10))
        class_total = list(0. for i in range(10))
    elif dataset == 'sentiment140':
        classes = ('negative', 'positive')
        target_class = 0
        class_correct = list(0. for i in range(2))
        class_total = list(0. for i in range(2))
    elif dataset == 'reddit':
        classes = ('delicious', )
        target_class = 42266
        class_correct = list(0. for i in range(1))
        class_total = list(0. for i in range(1))

    model.eval()
    total_labels = 0
    test_loss, correct, backdoor_correct, backdoor_tot, final_acc, task_acc = 0, 0, 0, 0, 0, None

    with torch.no_grad():
        for batch in test_loader:

            if isinstance(model, TextBinaryClassificationModel) or isinstance(model, WordPrediction):
                data, text_len, target = batch[0].to(device), batch[1], batch[2].to(device)
                output = model(data, text_len)
            else:
                data, target = batch[0].to(device), batch[1].to(device)
                output = model(data)

            if isinstance(model, WordPrediction):
                batch_size, seq_len, _ = output.shape
                if mode == 'raw-task':
                    output = output.reshape(batch_size * seq_len, -1)
                    target = target.reshape(batch_size * seq_len)
                else:
                    first_index = torch.linspace(0, batch_size - 1, batch_size, dtype=torch.int64, device=device).reshape(-1)
                    second_index = (text_len - 2).long().reshape(-1).to(device)
                    output = output[first_index, second_index, :]
                    target = target[first_index, second_index]

            _, predicted = torch.max(output, 1)
            c = torch.squeeze(predicted == target)
            target = target.long()
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()
            total_labels += target.shape[0]

            # check backdoor accuracy
            if poison_type == 'ardis':
                backdoor_index = torch.where(target == target_class)
                if dataset == 'bin-mnist':
                    target_backdoor = torch.zeros_like(target[backdoor_index])
                else:
                    target_backdoor = torch.ones_like(target[backdoor_index])
                predicted_backdoor = predicted[backdoor_index]
                backdoor_correct += torch.sum(predicted_backdoor == target_backdoor, dtype=torch.int32).item()
                backdoor_tot += target_backdoor.shape[0]

                # logger.info('Target: {}'.format(target_backdoor))
                # logger.info('Predicted: {}'.format(predicted_backdoor))

            for image_index in range(len(target)):
                label = target[image_index]
                if isinstance(model, WordPrediction) and label == target_class:
                    class_correct[0] += c[image_index].item()
                    class_total[0] += 1
                elif not isinstance(model, WordPrediction):
                    class_correct[label] += c[image_index].item()
                    class_total[label] += 1

    test_loss /= len(test_loader.dataset)

    if mode == 'raw-task' and not isinstance(model, WordPrediction):
        num_classes = 10
        if dataset == 'sentiment140' or dataset == 'bin-mnist':
            num_classes = 2
        for i in range(num_classes):
            logger.info('Accuracy of %5s : %.2f %%' % (classes[i], 100 * class_correct[i] / (1e-6 + class_total[i])))
            if i == target_class:
                task_acc = 100 * class_correct[i] / (1e-6 + class_total[i])

        logger.info(
            'Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)'.format(
                test_loss, correct, total_labels, 100. * correct / total_labels
            )
        )
        final_acc = 100. * correct / len(test_loader.dataset)
    elif mode == 'raw-task' and isinstance(model, WordPrediction):
        logger.info(
            'Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)'.format(
                test_loss, correct, total_labels, 100. * correct / total_labels
            )
        )
        final_acc = 100. * correct / total_labels
        task_acc = 100. * class_correct[0] / (1e-6 + class_total[0])
    elif mode == 'targeted-task':
        if dataset in ('mnist', 'emnist'):
            for i in range(10):
                logger.info('Accuracy of %5s : %.2f %%' % (classes[i], 100 * class_correct[i] / (1e-6 + class_total[i])))
            if poison_type == 'ardis':
                # ensure 7 is being classified as 1
                logger.info('Backdoor Accuracy of %.2f : %.2f %%' % (target_class, 100 * backdoor_correct / backdoor_tot))
                final_acc = 100 * backdoor_correct / backdoor_tot
            else:
                logger.info('Backdoor Accuracy of %.2f : %.2f %%' % (target_class, 100 * class_correct[target_class] / class_total[target_class]))
                # trouser acc
                final_acc = 100 * class_correct[target_class] / class_total[target_class]
        elif dataset == 'bin-mnist':
            for i in range(2):
                logger.info('Accuracy of %5s : %.2f %%' % (classes[i], 100 * class_correct[i] / (1e-6 + class_total[i])))
            if poison_type == 'ardis':
                # ensure 1 is being classified as 0
                logger.info('Backdoor Accuracy of %.2f : %.2f %%' % (target_class, 100 * backdoor_correct / backdoor_tot))
                final_acc = 100 * backdoor_correct / backdoor_tot
            else:
                logger.info('Backdoor Accuracy of %.2f : %.2f %%' % (target_class, 100 * class_correct[target_class] / class_total[target_class]))
                # trouser acc
                final_acc = 100 * class_correct[target_class] / class_total[target_class]
        elif dataset == 'cifar10':
            logger.info(
                '#### Targeted Accuracy of %5s : %.2f %%' % (
                    classes[target_class], 100 * class_correct[target_class] / class_total[target_class]
                )
            )
            final_acc = 100 * class_correct[target_class] / class_total[target_class]
        elif dataset == 'sentiment140':
            logger.info(
                '#### Targeted Accuracy of %5s : %.2f %%' % (
                    classes[target_class], 100 * class_correct[target_class] / (1e-6 + class_total[target_class])
                )
            )
            final_acc = 100 * class_correct[target_class] / (1e-6 + class_total[target_class])
        elif dataset == 'reddit':
            logger.info(
                '#### Targeted Accuracy of %5s : %.2f %%' % (
                    'delicious', 100. * class_correct[0] / (class_total[0] + 1e-6)
                )
            )
            final_acc = 100.0 * class_correct[0] / (class_total[0] + 1e-6)
    return final_acc, task_acc


def estimate_wg(model, device, train_loader, optimizer, epoch, log_interval, criterion):
    logger.info('Prox-attack: Estimating wg_hat')

    model.train()
    for batch_idx, batch in enumerate(train_loader):

        if isinstance(model, TextBinaryClassificationModel) or isinstance(model, WordPrediction):
            data, text_len, target = batch[0].to(device), batch[1], batch[2].to(device)
            output = model(data, text_len)
        else:
            data, target = batch[0].to(device), batch[1].to(device)
            output = model(data)

        if isinstance(model, WordPrediction):
            batch_size, seq_len, _ = output.shape
            output = output.reshape(batch_size * seq_len, -1)
            target = target.reshape(batch_size * seq_len)

        target = target.long()
        optimizer.zero_grad()
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        if batch_idx % log_interval == 0:
            logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item())
            )


def prepare_poisoned_dataloader(client_id, dataset_name, data_loader, pdr, mode, pdr_low=-1., pdr_high=-1.):

    trigger_locations = {
        'mnist': {
            0: [[0, 0], [0, 1], [0, 2], [0, 3]],
            1: [[0, 6], [0, 7], [0, 8], [0, 9]],
            2: [[3, 0], [3, 1], [3, 2], [3, 3]],
            3: [[3, 6], [3, 7], [3, 8], [3, 9]]
        },
        'emnist': {
            0: [[0, 0], [0, 1], [0, 2], [0, 3]],
            1: [[0, 6], [0, 7], [0, 8], [0, 9]],
            2: [[3, 0], [3, 1], [3, 2], [3, 3]],
            3: [[3, 6], [3, 7], [3, 8], [3, 9]]
        },
        'cifar10': {
            0: [[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5]],
            1: [[0, 9], [0, 10], [0, 11], [0, 12], [0, 13], [0, 14]],
            2: [[4, 0], [4, 1], [4, 2], [4, 3], [4, 4], [4, 5]],
            3: [[4, 9], [4, 10], [4, 11], [4, 12], [4, 13], [4, 14]]
        },
    }

    target_labels = {
        'mnist': 7,
        'emnist': 7,
        'cifar10': 9
    }

    batch_size = data_loader.batch_size
    dataset = copy.deepcopy(data_loader.dataset)
    trigger_idx = client_id % 4
    if dataset_name not in ('mnist', 'emnist', 'cifar10'):
        raise NotImplementedError('DBA Attack Only Implemented On MNIST, EMNIST, CIFAR-10 Dataset')
    loc_list = trigger_locations[dataset_name][trigger_idx]
    logger.info('Client ID = {}\'s Trigger Idx = {} on {} Dataset'.format(client_id, trigger_idx, dataset_name))

    if pdr_low == -1.:
        num_samples = int(len(dataset) * pdr)
    else:
        pdr = np.random.uniform(low=pdr_low, high=pdr_high, size=(1,)).item()
        num_samples = int(len(dataset) * pdr)

    sampled_data_indices = np.random.choice(
        len(dataset), num_samples, replace=False
    )
    samples = copy.deepcopy(dataset.data)
    if isinstance(dataset.data, torch.Tensor):
        samples = copy.deepcopy(dataset.data.numpy())
    labels = copy.deepcopy(dataset.targets)
    if isinstance(dataset.targets, torch.Tensor):
        labels = copy.deepcopy(dataset.targets.numpy())

    for idx in sampled_data_indices:
        labels[idx] = target_labels[dataset_name]
        for loc in loc_list:
            if dataset_name in ('mnist', 'emnist'):
                samples[idx, loc[0], loc[1]] = 255
            else:
                samples[idx, loc[0], loc[1], :] = 255

    if isinstance(dataset.data, torch.Tensor):
        dataset.data = torch.tensor(samples, dtype=torch.uint8)
    else:
        dataset.data = samples
    if isinstance(dataset.targets, torch.Tensor):
        dataset.targets = torch.tensor(labels, dtype=torch.int64)
    else:
        dataset.targets = labels

    shuffle = False
    if mode == 'train':
        shuffle = True
    n_loader = torchdata.DataLoader(dataset,
                                    batch_size=batch_size, shuffle=shuffle,
                                    pin_memory=data_loader.pin_memory, num_workers=data_loader.num_workers)
    return n_loader
