import copy
import logging
from collections import OrderedDict

import numpy as np
import torch
import torch.utils.data as torchdata

from models import LeNetV2, get_vgg_model, TextBinaryClassificationModel, WordPrediction

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


def get_results_filename(poison_type, attack_method, model_replacement, project_frequency, defense_method, norm_bound,
                         prox_attack, instance='benchmark', fixed_pool=False, model_arch='vgg9'):
    filename = '{}_{}_{}'.format(poison_type, model_arch, attack_method)
    if fixed_pool:
        filename += '_fixed_pool'

    if model_replacement:
        filename += '_with_replacement'
    else:
        filename += '_without_replacement'

    if attack_method == 'pgd':
        filename += '_1_{}'.format(project_frequency)

    if prox_attack:
        filename += '_prox_attack'

    if defense_method in ('norm-clipping', 'norm-clipping-adaptive', 'weak-dp'):
        filename += '_{}_m_{}'.format(defense_method, norm_bound)
    else:
        filename += '_{}'.format(defense_method)

    filename = f'{instance}_{filename}_acc_results.csv'
    print(f'filename: {filename}')

    return filename


def calc_norm_diff(gs_model, vanilla_model, epoch, fl_round, mode='bad'):
    norm_diff = None
    for p_index, p in enumerate(gs_model.parameters()):
        if norm_diff is None:
            norm_diff = torch.norm(list(gs_model.parameters())[p_index] - list(vanilla_model.parameters())[p_index]) ** 2
        else:
            norm_diff += torch.norm(list(gs_model.parameters())[p_index] - list(vanilla_model.parameters())[p_index]) ** 2
    norm_diff = torch.sqrt(norm_diff).item()
    if mode == 'bad':
        logger.info('===> ND `|w_bad-w_g|` in local epoch: {} | FL round: {} |, is {}'.format(epoch, fl_round, norm_diff))
    elif mode == 'normal':
        logger.info('===> ND `|w_normal-w_g|` in local epoch: {} | FL round: {} |, is {}'.format(epoch, fl_round, norm_diff))
    elif mode == 'avg':
        logger.info('===> ND `|w_avg-w_g|` in local epoch: {} | FL round: {} |, is {}'.format(epoch, fl_round, norm_diff))

    return norm_diff


def fed_avg_aggregator(net_avg, net_list, net_freq, device, model='lenet', dataset='mnist'):

    previous_net_avg = copy.deepcopy(net_avg)
    if model == 'lenet':
        if dataset == 'bin-mnist':
            net_avg = LeNetV2(num_classes=2).to(device)
        else:
            net_avg = LeNetV2(num_classes=10).to(device)
    elif model in ('vgg9', 'vgg11', 'vgg13', 'vgg16'):
        net_avg = get_vgg_model(model).to(device)
    elif model == 'text_bc':
        params = {
            'vocab_size': 122971,
            'embedding_dim': 50,
            'hidden_dim': 32,
            'output_dim': 2,
            'num_layers': 2,
            'bidirectional': False,
            'pad_idx': 1,
            'dropout': 0.5
        }
        net_avg = TextBinaryClassificationModel(params=params).to(device)
    elif model == 'word_predict':
        params = {
            'vocab_size': 49999,
            'embedding_dim': 50,
            'hidden_dim': 64,
            'output_dim': 49999,
            'n_layers': 2,
            'bidirectional': False,
            'pad_idx': 0,
            'dropout': 0.5
        }
        net_avg = WordPrediction(**params).to(device)
    else:
        raise NotImplementedError('Model {} Is Not Implemented'.format(model))

    whole_aggregator = []
    for p_index, p in enumerate(net_avg.parameters()):
        # initial
        params_aggregator = torch.zeros(p.size()).to(device)
        for net_index, net in enumerate(net_list):
            # we assume the adv model always comes to the beginning
            params_aggregator += copy.deepcopy(
                net_freq[net_index] * (
                        list(net.parameters())[p_index].data - list(previous_net_avg.parameters())[p_index].data
                )
            )
        params_aggregator += copy.deepcopy(list(previous_net_avg.parameters())[p_index].data)
        whole_aggregator.append(params_aggregator)

    for p_index, p in enumerate(net_avg.parameters()):
        p.data = whole_aggregator[p_index]
    return net_avg


def estimate_wg(model, device, train_loader, optimizer, epoch, log_interval, criterion):
    logger.info('Prox-attack: Estimating wg_hat')

    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        if batch_idx % log_interval == 0:
            logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item())
            )


def flatten_tensors(tensors):
    """
    Reference: https://github.com/facebookresearch/stochastic_gradient_push
    Flatten dense tensors into a contiguous 1D buffer. Assume tensors are of
    same dense type.
    Since inputs are dense, the resulting tensor will be a concatenated 1D
    buffer. Element-wise operation on this buffer will be equivalent to
    operating individually.
    Arguments:
        tensors (Iterable[Tensor]): dense tensors to flatten.
    Returns:
        A 1D buffer containing input tensors.
    """
    if len(tensors) == 1:
        return tensors[0].view(-1).clone()
    flat = torch.cat([t.view(-1) for t in tensors], dim=0)
    return flat


def flatten_model(model):
    ten = torch.cat([flatten_tensors(i) for i in model.parameters()])
    return ten


def unflatten_tensors(flat, tensors):
    """
    Reference: https://github.com/facebookresearch/stochastic_gradient_push
    View a flat buffer using the sizes of tensors. Assume that tensors are of
    same dense type, and that flat is given by flatten_dense_tensors.
    Arguments:
        flat (Tensor): flattened dense tensors to unflatten.
        tensors (Iterable[Tensor]): dense tensors whose sizes will be used to unflatten flat.
    Returns:
        Unflattened dense tensors with sizes same as tensors and values from flat.
    """
    outputs = []
    offset = 0
    for tensor in tensors:
        numel = tensor.numel()
        outputs.append(flat.narrow(0, offset, numel).view_as(tensor))
        offset += numel
    return tuple(outputs)


def unflatten_model(flat, model):
    count = 0
    output = []
    for tensor in model.parameters():
        n = tensor.numel()
        output.append(flat[count: count + n].view_as(tensor))
        count += n
    output = tuple(output)
    temp = OrderedDict()
    for i, j in enumerate(model.state_dict().keys()):
        temp[j] = output[i]
    return temp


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

    test_loss /= len(test_loader)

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


def prepare_poisoned_dataloader(dataset_name, data_loader, pdr, mode):

    # locations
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
    if dataset_name not in ('mnist', 'emnist', 'cifar10'):
        raise NotImplementedError('DBA Attack Only Implemented On MNIST, EMNIST, CIFAR-10 Dataset')
    loc_list = []
    for idx in trigger_locations[dataset_name]:
        loc_list.extend(trigger_locations[dataset_name][idx])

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
