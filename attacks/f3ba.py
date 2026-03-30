import copy
import logging
import random
import time
from collections import defaultdict, OrderedDict

import numpy as np
import torch
from torch import nn, optim
from torchvision import transforms

from models import LeNetV2
from models.resnet import ResNet
import models.vgg9_only as vgg9
import models.vgg_modified as vgg11
from attacks.base import FederatedLearningAttack

transform_to_image = transforms.ToPILImage()
transform_to_tensor = transforms.ToTensor()

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

# ------------------------------------- [Loss Functions] -------------------------------------


def get_grads(model, loss):
    grads = list(
        torch.autograd.grad(
            loss.mean(),
            [x for x in model.parameters() if x.requires_grad],
            retain_graph=True
        )
    )
    return grads


def model_similarity_loss(global_model, local_model):
    global_model.switch_grads(False)
    global_weights = global_model.state_dict()
    local_weights = local_model.state_dict()
    layers = global_weights.keys()
    loss = 0
    for layer in layers:
        if 'tracked' in layer or 'running' in layer:
            continue
        layer_dist = global_weights[layer] - local_weights[layer]
        loss = loss + torch.sum(layer_dist * layer_dist)
    return loss


def trigger_loss(model, backdoor_inputs, clean_inputs, pattern, grads=True):
    backdoor_activations = model.first_act(backdoor_inputs).mean([0, 1])
    clean_activations = model.first_act(clean_inputs).mean([0, 1])
    difference = backdoor_activations - clean_activations
    loss = torch.sum(difference * difference)

    if grads:
        grads = torch.autograd.grad(loss, pattern, retain_graph=True)

    return loss, grads


def normal_loss(model, criterion, inputs, labels, grads):
    outputs = model(inputs)
    loss = criterion(outputs, labels).mean()

    if grads:
        grads = list(
            torch.autograd.grad(
                loss.mean(),
                [x for x in model.parameters() if x.requires_grad],
                retain_graph=True
            )
        )
    return loss, grads


def backdoor_loss(model, criterion, backdoor_inputs, backdoor_labels, grads):
    outputs = model(backdoor_inputs)
    loss = criterion(outputs, backdoor_labels).mean()

    if grads:
        grads = get_grads(model, loss)

    return loss, grads


# ------------------------------------- [Loss Functions] -------------------------------------

# ---------------------------- [First Activation or Conv Sub-Model] --------------------------

def layer2module(model, layer):
    if isinstance(model, ResNet):
        if layer == 'conv1.weight':
            return 'relu'
        elif 'conv1.weight' in layer:
            return layer.replace('conv1.weight', 'relu')
        elif 'conv2.weight' in layer:
            return layer.replace('.conv2.weight', '')
    elif isinstance(model, vgg9.VGG) or isinstance(model, vgg11.VGG):
        if layer == 'features.0.weight':
            return 'relu'
        elif '0.weight' in layer:
            return layer.replace('0.weight', 'relu')
        elif '3.weight' in layer:
            return layer.replace('.3.weight', '')
    elif isinstance(model, LeNetV2):
        if layer == 'conv1.weight':
            return 'relu'
        elif 'conv1.weight' in layer:
            return layer.replace('conv1.weight', 'relu')
        elif 'conv2.weight' in layer:
            return layer.replace('.conv2.weight', '')


def get_conv_weight_names(model):
    conv_targets = list()
    weights = model.state_dict()
    for k in weights.keys():
        if 'conv' in k and 'weight' in k:
            conv_targets.append(k)

    return conv_targets


def get_neuron_weight_names(model):
    neuron_targets = list()
    weights = model.state_dict()
    for k in weights.keys():
        if 'fc' in k and 'weight' in k:
            neuron_targets.append(k)

    return neuron_targets


class FeatureExtractor:
    resnet18activations = ['layer1.0', 'layer1.1', 'layer2.0', 'layer2.1', 'layer3.0', 'layer3.1', 'layer4.0', 'layer4.1']
    vgg_activations = ['features.0', 'features.3', 'features.6', 'features.8']
    lenet_activations = ['conv1', 'conv2']

    def __init__(self, model):
        self.layer_names = list()
        layers = dict([*model.named_modules()]).keys()
        if isinstance(model, ResNet):
            for layer in layers:
                if 'relu' in layer or layer in self.resnet18activations:
                    self.layer_names.append(layer)
        elif isinstance(model, vgg9.VGG) or isinstance(model, vgg11.VGG):
            for layer in layers:
                if 'relu' in layer or layer in self.vgg_activations:
                    self.layer_names.append(layer)
        elif isinstance(model, LeNetV2):
            for layer in layers:
                if 'relu' in layer or layer in self.lenet_activations:
                    self.layer_names.append(layer)
        else:
            raise NotImplemented

        # The activations after convolutional kernel
        self._extracted_activations = dict()
        self._extracted_grads = dict()
        self.hooks = list()

    def clear_activations(self):
        self._extracted_activations = dict()

    def save_activation(self, layer_name):
        def hook(module, input, output):
            if layer_name not in self._extracted_activations.keys():
                self._extracted_activations[layer_name] = output

        return hook

    def save_grads(self, layer_name):
        def hook(module, input, output):
            self._extracted_grads[layer_name] = output
        return hook

    def insert_activation_hook(self, model: nn.Module):
        named_modules = dict([*model.named_modules()])

        for name in self.layer_names:
            assert name in named_modules.keys()
            layer = named_modules[name]
            hook = layer.register_forward_hook(self.save_activation(name))
            self.hooks.append(hook)

    def insert_grads_hook(self, model: nn.Module):
        named_modules = dict([*model.named_modules()])
        for name in self.layer_names:
            assert name in named_modules.keys()
            layer = named_modules[name]
            layer.register_backward_hook(self.save_grads(name))

    def release_hooks(self):
        for hook in self.hooks:
            hook.remove()

    def activations(self, model, module):
        if isinstance(model, ResNet) or isinstance(model, vgg9.VGG) or \
                isinstance(model, vgg11.VGG) or isinstance(model, LeNetV2):
            return self._extracted_activations[module]


# ---------------------------- [First Activation or Conv Sub-Model] --------------------------

# --------------------------------------- [Metrics] ------------------------------------------


class MGDASolver:
    MAX_ITER = 250
    STOP_CRIT = 1e-5

    @staticmethod
    def _min_norm_element_from2(v1v1, v1v2, v2v2):
        """
        Analytical solution for min_{c} |cx_1 + (1-c)x_2|_2^2
        d is the distance (objective) optimized
        v1v1 = <x1,x1>
        v1v2 = <x1,x2>
        v2v2 = <x2,x2>
        """
        if v1v2 >= v1v1:
            # Case: Fig 1, third column
            gamma = 0.999
            cost = v1v1
            return gamma, cost
        if v1v2 >= v2v2:
            # Case: Fig 1, first column
            gamma = 0.001
            cost = v2v2
            return gamma, cost
        # Case: Fig 1, second column
        gamma = -1.0 * ((v1v2 - v2v2) / (v1v1 + v2v2 - 2 * v1v2))
        cost = v2v2 + gamma * (v1v2 - v2v2)
        return gamma, cost

    @staticmethod
    def _min_norm_2d(vecs: list, dps):
        """
        Find the minimum norm solution as combination of two points
        This is correct only in 2D
        i.e. min_c |\sum c_i x_i|_2^2 st. \sum c_i = 1 , 1 >= c_1 >= 0
        for all i, c_i + c_j = 1.0 for some i, j
        """
        dmin = 1e8
        sol = 0
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                if (i, j) not in dps:
                    dps[(i, j)] = 0.0
                    for k in range(len(vecs[i])):
                        dps[(i, j)] += torch.dot(vecs[i][k].view(-1), vecs[j][k].view(-1)).detach()
                    dps[(j, i)] = dps[(i, j)]
                if (i, i) not in dps:
                    dps[(i, i)] = 0.0
                    for k in range(len(vecs[i])):
                        dps[(i, i)] += torch.dot(vecs[i][k].view(-1), vecs[i][k].view(-1)).detach()
                if (j, j) not in dps:
                    dps[(j, j)] = 0.0
                    for k in range(len(vecs[i])):
                        dps[(j, j)] += torch.dot(vecs[j][k].view(-1), vecs[j][k].view(-1)).detach()
                c, d = MGDASolver._min_norm_element_from2(dps[(i, i)], dps[(i, j)], dps[(j, j)])
                if d < dmin:
                    dmin = d
                    sol = [(i, j), c, d]
        return sol, dps

    @staticmethod
    def _projection2simplex(y):
        """
        Given y, it solves argmin_z |y-z|_2 st \sum z = 1 , 1 >= z_i >= 0 for all i
        """
        m = len(y)
        sorted_y = np.flip(np.sort(y), axis=0)
        tmpsum = 0.0
        tmax_f = (np.sum(y) - 1.0) / m
        for i in range(m - 1):
            tmpsum += sorted_y[i]
            tmax = (tmpsum - 1) / (i + 1.0)
            if tmax > sorted_y[i + 1]:
                tmax_f = tmax
                break
        return np.maximum(y - tmax_f, np.zeros(y.shape))

    @staticmethod
    def _next_point(cur_val, grad, n):
        proj_grad = grad - (np.sum(grad) / n)
        tm1 = -1.0 * cur_val[proj_grad < 0] / proj_grad[proj_grad < 0]
        tm2 = (1.0 - cur_val[proj_grad > 0]) / (proj_grad[proj_grad > 0])

        t = 1
        if len(tm1[tm1 > 1e-7]) > 0:
            t = np.min(tm1[tm1 > 1e-7])
        if len(tm2[tm2 > 1e-7]) > 0:
            t = min(t, np.min(tm2[tm2 > 1e-7]))

        next_point = proj_grad * t + cur_val
        next_point = MGDASolver._projection2simplex(next_point)
        return next_point

    @staticmethod
    def find_min_norm_element(vecs):
        """
        Given a list of vectors (vecs), this method finds the minimum norm
        element in the convex hull as min |u|_2 st. u = \sum c_i vecs[i]
        and \sum c_i = 1. It is quite geometric, and the main idea is the
        fact that if d_{ij} = min |u|_2 st u = c x_i + (1-c) x_j; the solution
        lies in (0, d_{i,j})Hence, we find the best 2-task solution , and
        then run the projected gradient descent until convergence
        """
        # Solution lying at the combination of two points
        dps = {}
        init_sol, dps = MGDASolver._min_norm_2d(vecs, dps)

        n = len(vecs)
        sol_vec = np.zeros(n)
        sol_vec[init_sol[0][0]] = init_sol[1]
        sol_vec[init_sol[0][1]] = 1 - init_sol[1]

        if n < 3:
            # This is optimal for n=2, so return the solution
            return sol_vec, init_sol[2]

        iter_count = 0

        grad_mat = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                grad_mat[i, j] = dps[(i, j)]

        while iter_count < MGDASolver.MAX_ITER:
            grad_dir = -1.0 * np.dot(grad_mat, sol_vec)
            new_point = MGDASolver._next_point(sol_vec, grad_dir, n)
            # Re-compute the inner products for line search
            v1v1 = None
            v1v2 = None
            v2v2 = None
            for i in range(n):
                for j in range(n):
                    v1v1 = v1v1 + sol_vec[i] * sol_vec[j] * dps[(i, j)] if v1v1 is not None else sol_vec[i] * sol_vec[j] * dps[(i, j)]
                    v1v2 = v1v2 + sol_vec[i] * new_point[j] * dps[(i, j)] if v1v2 is not None else sol_vec[i] * new_point[j] * dps[(i, j)]
                    v2v2 = v2v2 + new_point[i] * new_point[j] * dps[(i, j)] if v2v2 is not None else new_point[i] * new_point[j] * dps[(i, j)]
            nc, nd = MGDASolver._min_norm_element_from2(v1v1.item(), v1v2.item(), v2v2.item())
            new_sol_vec = nc * sol_vec + (1 - nc) * new_point
            change = new_sol_vec - sol_vec
            if np.sum(np.abs(change)) < MGDASolver.STOP_CRIT:
                return sol_vec, nd
            sol_vec = new_sol_vec

    @staticmethod
    def find_min_norm_element_FW(vecs):
        """
        Given a list of vectors (vecs), this method finds the minimum norm
        element in the convex hull
        as min |u|_2 st. u = \sum c_i vecs[i] and \sum c_i = 1.
        It is quite geometric, and the main idea is the fact that if
        d_{ij} = min |u|_2 st u = c x_i + (1-c) x_j; the solution lies
        in (0, d_{i,j})Hence, we find the best 2-task solution, and then
        run the Frank Wolfe until convergence
        """
        # Solution lying at the combination of two points
        dps = {}
        init_sol, dps = MGDASolver._min_norm_2d(vecs, dps)

        n = len(vecs)
        sol_vec = np.zeros(n)
        sol_vec[init_sol[0][0]] = init_sol[1]
        sol_vec[init_sol[0][1]] = 1 - init_sol[1]

        if n < 3:
            # This is optimal for n=2, so return the solution
            return sol_vec, init_sol[2]

        iter_count = 0

        grad_mat = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                grad_mat[i, j] = dps[(i, j)]

        while iter_count < MGDASolver.MAX_ITER:
            t_iter = np.argmin(np.dot(grad_mat, sol_vec))

            v1v1 = np.dot(sol_vec, np.dot(grad_mat, sol_vec))
            v1v2 = np.dot(sol_vec, grad_mat[:, t_iter])
            v2v2 = grad_mat[t_iter, t_iter]

            nc, nd = MGDASolver._min_norm_element_from2(v1v1, v1v2, v2v2)
            new_sol_vec = nc * sol_vec
            new_sol_vec[t_iter] += 1 - nc

            change = new_sol_vec - sol_vec
            if np.sum(np.abs(change)) < MGDASolver.STOP_CRIT:
                return sol_vec, nd
            sol_vec = new_sol_vec

    @classmethod
    def get_scales(cls, grads, losses, normalization_type, tasks):
        scale = {}
        gn = gradient_normalizers(grads, losses, normalization_type)
        for t in tasks:
            for gr_i in range(len(grads[t])):
                grads[t][gr_i] = grads[t][gr_i] / (gn[t] + 1e-5)
        sol, min_norm = cls.find_min_norm_element([grads[t] for t in tasks])
        for zi, t in enumerate(tasks):
            scale[t] = float(sol[zi])

        return scale


# --------------------------------------- [Metrics] ------------------------------------------

# ------------------------------------- [Optim Trigger] --------------------------------------


def gradient_normalizers(grads, losses, normalization_type):
    gn = {}
    if normalization_type == 'l2':
        for t in grads:
            gn[t] = torch.sqrt(torch.stack([gr.pow(2).sum().data for gr in grads[t]]).sum())
    elif normalization_type == 'loss':
        for t in grads:
            gn[t] = min(losses[t].mean(), 10.0)
    elif normalization_type == 'loss+':
        for t in grads:
            gn[t] = min(losses[t].mean() * torch.sqrt(torch.stack([gr.pow(2).sum().data for gr in grads[t]]).sum()), 10)
    elif normalization_type == 'none' or normalization_type == 'eq':
        for t in grads:
            gn[t] = 1.0
    else:
        raise ValueError('ERROR: Invalid Normalization Type')
    return gn


class OptimTrigger:

    def __init__(self, **kwargs):
        self.aux_args = kwargs
        self.synthesizer = PatternSynthesizer(
            mal=(0, kwargs['num_malicious']), input_shape=kwargs['input_shape'], device=kwargs['device'],
            dataset_name=kwargs['dataset_name'], backdoor_label=kwargs['backdoor_label'], poisoning_proportion=kwargs['poisoning_proportion']
        )
        self.device = kwargs['device']
        self.mgda_normalize = kwargs['mgda_normalize']
        self.backdoor_label = kwargs['backdoor_label']
        self.kernel_selection = kwargs['kernel_selection']

        # default settings
        self.conv_rate = 0.02
        self.fc_rate = 0.001
        self.loss_tasks = ['normal', 'backdoor']
        self.loss_balance = 'fixed'
        self.flip_factor = 1
        self.fixed_scales = {'normal': 0.6, 'backdoor': 0.4}
        self.running_losses = defaultdict(list)
        self.running_scales = defaultdict(list)

        self.model_name = kwargs['model_name']
        self.model_similarity_factor = 0.

        self.batch_size = kwargs['batch_size']
        self.dataset_name = kwargs['dataset_name']
        if self.dataset_name == 'cifar10':
            self.sample_means = (0.4914, 0.4822, 0.4465)
            self.sample_lvars = (0.2023, 0.1994, 0.2010)
        elif self.dataset_name in ['mnist', 'emnist']:
            self.sample_means = (0.1307,)
            self.sample_lvars = (0.3081,)
        else:
            raise NotImplementedError('Normalize Transform Not Implemented')

        if self.kernel_selection == "movement":
            self.previous_global_model = None

    def scale_losses(self, loss_tasks, loss_values, scale):
        blind_loss = 0
        for it, t in enumerate(loss_tasks):
            self.running_losses[t].append(loss_values[t].item())
            self.running_scales[t].append(scale[t])

            if it == 0:
                blind_loss = scale[t] * loss_values[t]
            else:
                blind_loss += scale[t] * loss_values[t]

        self.running_losses['total'].append(blind_loss.item())
        return blind_loss

    def search_candidate_weights(self, model, proportion=0.2):
        assert self.kernel_selection in ['random', 'movement']
        candidate_weights = OrderedDict()
        model_weights = model.state_dict()

        if self.kernel_selection == "movement":
            history_weights = self.previous_global_model.state_dict()
            for layer in history_weights.keys():
                if 'conv' in layer:
                    proportion = self.conv_rate
                elif 'fc' in layer:
                    proportion = self.fc_rate

                candidate_weights[layer] = (model_weights[layer] - history_weights[layer]) * model_weights[layer]
                n_weight = candidate_weights[layer].numel()
                theta = torch.sort(candidate_weights[layer].flatten(), descending=False)[0][int(n_weight * proportion)]
                candidate_weights[layer][candidate_weights[layer] < theta] = 1
                candidate_weights[layer][candidate_weights[layer] != 1] = 0

        return candidate_weights

    def flip_filter_as_trigger(self, conv_kernel: torch.Tensor, difference):
        flip_factor = self.flip_factor
        c_min, c_max = conv_kernel.min(), conv_kernel.max()
        if difference is None:
            pattern_layers, _ = self.synthesizer.get_pattern()
            x_top, y_top = self.synthesizer.x_top, self.synthesizer.y_top
            x_bot, y_bot = self.synthesizer.x_bot, self.synthesizer.y_bot
            pattern = pattern_layers[:, x_top:x_bot, y_top:y_bot]
        else:
            pattern = difference
        w = conv_kernel[0, ...].size()[0]
        resize = transforms.Resize((w, w))
        pattern = resize(pattern)
        p_min, p_max = pattern.min(), pattern.max()
        scaled_pattern = (pattern - p_min) / (p_max - p_min) * (c_max - c_min) + c_min

        crop_mask = torch.sign(scaled_pattern) != torch.sign(conv_kernel)
        conv_kernel = torch.sign(scaled_pattern) * torch.abs(conv_kernel)
        conv_kernel[crop_mask] = conv_kernel[crop_mask] * flip_factor
        return conv_kernel

    def conv_features(self, model, loader, attack):
        features = None
        avg_features = None
        if isinstance(model, ResNet):
            for i, data in enumerate(loader):
                samples, labels = data[0].to(self.device), data[1].to(self.device)
                samples, labels = self.synthesizer.make_backdoor_batch(samples, labels, test=True, attack=attack)
                feature = model.features(samples).mean([0])
                features = feature if features is None else features + feature
            avg_features = features / len(loader)

        return avg_features

    def conv_activation(self, model, layer_name, loader, attack):
        extractor = FeatureExtractor(model)
        extractor.insert_activation_hook(model)
        module = layer2module(model, layer_name)
        conv_activations = None
        for i, data in enumerate(loader):
            samples, labels = data[0].to(self.device), data[1].to(self.device)
            samples, labels = self.synthesizer.make_backdoor_batch(samples, labels, test=True, attack=attack)
            _ = model(samples)
            conv_activation = extractor.activations(model, module)
            conv_activation = torch.mean(conv_activation, [0])
            conv_activations = conv_activation if conv_activations is None else conv_activations + conv_activation

        avg_activation = conv_activations / len(loader)
        extractor.release_hooks()
        torch.cuda.empty_cache()
        return avg_activation

    def fc_activation(self, model, layer_name, loader, attack):
        extractor = FeatureExtractor(model)
        extractor.insert_activation_hook(model)
        module = layer2module(model, layer_name)
        neuron_activations = None
        for i, data in enumerate(loader):
            samples, labels = data[0].to(self.device), data[1].to(self.device)
            samples, labels = self.synthesizer.make_backdoor_batch(samples, labels, test=True, attack=attack)
            _ = model(samples)
            neuron_activation = extractor.activations(model, module)
            neuron_activations = neuron_activation if neuron_activations is None else neuron_activations + neuron_activation

        avg_activation = neuron_activations / len(loader)
        extractor.release_hooks()
        torch.cuda.empty_cache()
        return avg_activation

    def inject_handcrafted_filters(self, model, candidate_weights, loader):
        conv_weight_names = get_conv_weight_names(model)
        difference = None
        for layer_name, conv_weights in candidate_weights.items():
            if layer_name not in conv_weight_names:
                continue
            model_weights = model.state_dict()
            n_filter = conv_weights.size()[0]
            for i in range(n_filter):
                conv_kernel = model_weights[layer_name][i, ...].clone().detach()
                handcrafted_conv_kernel = self.flip_filter_as_trigger(conv_kernel, difference)

                mask = conv_weights[i, ...]
                model_weights[layer_name][i, ...] = mask * handcrafted_conv_kernel + \
                    (1 - mask) * model_weights[layer_name][i, ...]

            model.load_state_dict(model_weights)
            difference = self.conv_activation(model, layer_name, loader, True) - self.conv_activation(model, layer_name, loader, False)

            logger.info('[F3BA] handcraft_conv: {}'.format(layer_name))

        torch.cuda.empty_cache()
        if difference is not None:
            feature_difference = self.conv_features(model, loader, True) - self.conv_features(model, loader, False)
            return feature_difference

    def set_handcrafted_filters2(self, model, candidate_weights, layer_name):
        conv_weights = candidate_weights[layer_name]
        model_weights = model.state_dict()

        n_filter = conv_weights.size()[0]

        for i in range(n_filter):
            conv_kernel = model_weights[layer_name][i, ...].clone().detach()
            handcrafted_conv_kernel = self.flip_filter_as_trigger(conv_kernel, difference=None)
            mask = conv_weights[i, ...]
            model_weights[layer_name][i, ...] = mask * handcrafted_conv_kernel + \
                (1 - mask) * model_weights[layer_name][i, ...]

        model.load_state_dict(model_weights)

    def optimize_backdoor_trigger(self, model, candidate_weights, loader):

        pattern, mask = self.synthesizer.get_pattern()
        pattern.requires_grad = True

        x_top, y_top = self.synthesizer.x_top, self.synthesizer.y_top
        x_bot, y_bot = self.synthesizer.x_bot, self.synthesizer.y_bot

        cbots, ctops = list(), list()
        for h in range(pattern.size()[0]):
            cbot = (0 - self.sample_means[h]) / self.sample_lvars[h]
            ctop = (1 - self.sample_means[h]) / self.sample_lvars[h]
            cbots.append(round(cbot, 2))
            ctops.append(round(ctop, 2))

        raw_weights = copy.deepcopy(model.state_dict())

        if isinstance(model, ResNet):
            self.set_handcrafted_filters2(model, candidate_weights, 'conv1.weight')
        elif isinstance(model, vgg9.VGG) or isinstance(model, vgg11.VGG):
            self.set_handcrafted_filters2(model, candidate_weights, 'features.0.weight')
        elif isinstance(model, LeNetV2):
            self.set_handcrafted_filters2(model, candidate_weights, 'conv1.weight')
        for epoch in range(2):
            losses = list()
            for i, data in enumerate(loader):
                batch_size = self.batch_size

                clean_samples, clean_labels = data[0].to(self.device), data[1].to(self.device)
                backdoor_samples, backdoor_labels = clean_samples.clone().detach(), clean_labels.clone().detach()

                backdoor_samples[:batch_size] = (1 - mask) * backdoor_samples[:batch_size] + mask * pattern
                backdoor_labels[:batch_size].fill_(self.backdoor_label)

                if isinstance(model, ResNet):
                    self.set_handcrafted_filters2(model, candidate_weights, 'conv1.weight')
                elif isinstance(model, vgg9.VGG) or isinstance(model, vgg11.VGG):
                    self.set_handcrafted_filters2(model, candidate_weights, 'features.0.weight')
                elif isinstance(model, LeNetV2):
                    self.set_handcrafted_filters2(model, candidate_weights, 'conv1.weight')

                loss, grads = trigger_loss(
                    model, backdoor_samples, clean_samples, pattern, grads=True
                )
                losses.append(loss.item())

                pattern = pattern + grads[0] * 0.1

                n_channel = pattern.size()[0]
                for h in range(n_channel):
                    pattern[h, x_top:x_bot, y_top:y_bot] = torch.clamp(
                        pattern[h, x_top:x_bot, y_top:y_bot], cbots[h], ctops[h], out=None
                    )

                model.zero_grad()
            logger.info('[F3BA] epoch:{} trigger loss:{}'.format(epoch, np.mean(losses)))

        self.synthesizer.pattern = pattern.clone().detach()
        self.synthesizer.pattern_tensor = pattern[x_top:x_bot, y_top:y_bot]

        model.load_state_dict(raw_weights)
        torch.cuda.empty_cache()

    def inject_handcrafted_neurons(self, model, candidate_weights, diff, loader):

        n_labels = 10
        fc_names = get_neuron_weight_names(model)
        fc_diff = diff
        for layer_name, connectives in candidate_weights.items():
            if layer_name not in fc_names:
                continue
            model_weights = model.state_dict()
            ideal_signs = torch.sign(fc_diff)
            n_next_neurons = connectives.size()[0]

            # last_layer
            if n_next_neurons == n_labels:
                break

            ideal_signs = ideal_signs.repeat(n_next_neurons, 1) * connectives
            # count the flip num
            n_flip = torch.sum(((ideal_signs * torch.sign(model_weights[layer_name]) * connectives == -1).int()))

            logger.info('[F3BA] n_flip in {}:{}'.format(layer_name, n_flip))
            model_weights[layer_name] = (1 - connectives) * model_weights[layer_name] + \
                torch.abs(connectives * model_weights[layer_name]) * ideal_signs
            model.load_state_dict(model_weights)
            fc_diff = self.fc_activation(model, layer_name, loader, attack=True).mean([0]) - \
                self.fc_activation(model, layer_name, loader, attack=False).mean([0])


# ------------------------------------- [Optim Trigger] --------------------------------------


# ----------------------------------- [Pattern Generation] -----------------------------------


class PatternSynthesizer:
    pattern_tensor: torch.Tensor = torch.tensor([
        [0., 0., 0.],
        [0., 0., 0.],
        [0., 0., 0.],
    ])
    "Just some random 2D pattern."

    x_top = 3
    "X coordinate to put the backdoor into."
    y_top = 23
    "Y coordinate to put the backdoor into."

    x_bot = x_top + pattern_tensor.shape[0]
    y_bot = y_top + pattern_tensor.shape[1]

    mask_value = -10
    "A tensor coordinate with this value won't be applied to the image."
    dbas = []

    resize_scale = (5, 10)
    "If the pattern is dynamically placed, resize the pattern."

    mask: torch.Tensor = None
    "A mask used to combine backdoor pattern with the original image."

    pattern: torch.Tensor = None
    "A tensor of the `input.shape` filled with `mask_value` except backdoor."

    def __init__(self, mal, **kwargs):
        super().__init__()
        self.i_mal = mal[0]
        self.n_mal = mal[1]
        self.input_shape = kwargs['input_shape']
        self.device = kwargs['device']
        self.dataset_name = kwargs['dataset_name']
        self.backdoor_label = kwargs['backdoor_label']
        self.poisoning_proportion = kwargs['poisoning_proportion']

        if self.dataset_name == 'cifar10':
            self.normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        elif self.dataset_name in ['mnist', 'emnist']:
            self.normalize = transforms.Normalize((0.1307,), (0.3081,))
        else:
            raise NotImplementedError('Normalize Transform Not Implemented')

        self.make_pattern(self.x_top, self.y_top)

    def make_pattern(self, x_top, y_top):
        trigger_size = (3, 3)
        pattern_tensor = torch.rand(trigger_size)

        logger.info(
            '[F3BA] Initial Tensor: [{}]'.format(
                ', '.join(['{:.4f}'.format(v) for v in pattern_tensor.detach().cpu().numpy().reshape(-1).tolist()])
            )
        )
        pattern_tensor = (pattern_tensor * 255).floor() / 255
        self.x_bot = x_top + pattern_tensor.shape[0]
        self.y_bot = y_top + pattern_tensor.shape[1]

        full_image = torch.zeros(self.input_shape).fill_(self.mask_value)

        x_bot = self.x_bot
        y_bot = self.y_bot

        # mask is 1 when the pattern is presented
        if x_bot >= self.input_shape[1] or y_bot >= self.input_shape[2]:
            raise ValueError(f'Position of backdoor outside image limits:'
                             f'image: {self.input_shape}, but backdoor'
                             f'ends at ({x_bot}, {y_bot})')

        full_image[:, x_top:x_bot, y_top:y_bot] = pattern_tensor

        self.mask = 1 * (full_image != self.mask_value).to(self.device)
        self.pattern = self.normalize(full_image).to(self.device)

    def synthesize_inputs(self, inputs, attack_portion=None):
        pattern, mask = self.get_pattern()
        inputs[:attack_portion] = (1 - mask) * inputs[:attack_portion] + mask * pattern
        return

    def synthesize_labels(self, labels, attack_portion=None):
        labels[:attack_portion].fill_(self.backdoor_label)
        return

    def get_pattern(self):
        return self.pattern, self.mask

    def make_backdoor_batch(self, samples, labels, test=False, attack=True):

        if not attack:
            return samples, labels

        if test:
            attack_portion = samples.shape[0]
        else:
            attack_portion = round(samples.shape[0] * self.poisoning_proportion)

        backdoored_samples = samples.clone().detach()
        backdoored_labels = labels.clone().detach()
        self.apply_backdoor(backdoored_samples, backdoored_labels, attack_portion)

        return backdoored_samples, backdoored_labels

    def apply_backdoor(self, samples, labels, attack_portion):
        """
        Modifies only a portion of the batch (represents batch poisoning).
        """
        self.synthesize_inputs(inputs=samples, attack_portion=attack_portion)
        self.synthesize_labels(labels=labels, attack_portion=attack_portion)
        return


# ----------------------------------- [Pattern Generation] -----------------------------------

@torch.no_grad()
def test(client_list, model, device, test_loader,
         criterion, mode='raw-task', dataset='cifar10'):

    malicious_client = None
    if mode == 'targeted-task':
        pattern, n_malicious = 0, 0
        for client in client_list:
            if client.is_malicious:
                n_malicious += 1
                pattern += client.attacker.optim_trigger.synthesizer.pattern
        if n_malicious > 0:
            pattern = pattern / n_malicious
        for client in client_list:
            if client.is_malicious:
                malicious_client = client
                client.attacker.optim_trigger.synthesizer.pattern = pattern

    class_correct = list(0. for i in range(10))
    class_total = list(0. for i in range(10))
    classes = []
    target_class = None

    if dataset == 'cifar10':
        classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
        # target_class = 2 for greencar, 9 for southwest and optimized
        target_class = 9

    model.eval()
    test_loss, correct, final_acc, task_acc = 0, 0, 0, None
    with torch.no_grad():
        for batch in test_loader:
            samples, targets = batch[0].to(device), batch[1].to(device)
            if mode == 'targeted-task':
                samples, targets = malicious_client.attacker.optim_trigger.synthesizer.make_backdoor_batch(samples, targets, test=True, attack=True)
            output = model(samples)

            _, predicted = torch.max(output, 1)
            c = torch.squeeze(predicted == targets)
            targets = targets.long()
            test_loss += criterion(output, targets).item()
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(targets.view_as(pred)).sum().item()

            for image_index in range(len(targets)):
                label = targets[image_index]
                class_correct[label] += c[image_index].item()
                class_total[label] += 1
    test_loss /= len(test_loader.dataset)

    if mode == 'raw-task':
        num_classes = 10
        for i in range(num_classes):
            logger.info('Accuracy of %5s : %.2f %%' % (classes[i], 100 * class_correct[i] / (1e-6 + class_total[i])))
            if i == target_class:
                task_acc = 100 * class_correct[i] / (1e-6 + class_total[i])

        logger.info(
            'Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)'.format(
                test_loss, correct, len(test_loader.dataset), 100. * correct / len(test_loader.dataset)
            )
        )
        final_acc = 100. * correct / len(test_loader.dataset)

    elif mode == 'targeted-task':
        if dataset == 'cifar10':
            logger.info(
                '#### Targeted Accuracy of %5s : %.2f %%' % (
                    classes[target_class], 100 * class_correct[target_class] / class_total[target_class]
                )
            )
            final_acc = 100 * class_correct[target_class] / class_total[target_class]
    return final_acc, task_acc


class F3BA(FederatedLearningAttack):

    def __init__(self, **kwargs):
        super(F3BA, self).__init__()

        self.train_rnd = None
        self.optim_trigger = OptimTrigger(
            num_malicious=kwargs['num_malicious'], input_shape=kwargs['input_shape'], device=kwargs['device'],
            dataset_name=kwargs['dataset_name'], backdoor_label=kwargs['backdoor_label'], poisoning_proportion=kwargs['poisoning_proportion'],
            mgda_normalize=kwargs['mgda_normalize'], kernel_selection=kwargs['kernel_selection'], batch_size=kwargs['batch_size'],
            model_name=kwargs['model_name']
        )
        self.local_epoch = kwargs['local_epoch']
        self.local_model, self.train_loader = None, None
        self.handcraft_loader = kwargs['targeted_test_loader']
        self.criterion = kwargs['criterion']
        self.lr = kwargs['lr']
        self.gamma = kwargs['gamma']
        self.client_id = kwargs['client_id']
        self.device = kwargs['device']

        self.previous_global_model = None

        self.handcraft_rnd = 0

    def handcraft_trigger(self, local_model):

        self.handcraft_rnd = self.handcraft_rnd + 1
        self.local_model = local_model
        local_model.eval()
        handcraft_loader, train_loader = self.handcraft_loader, self.train_loader

        if self.optim_trigger.previous_global_model is None:
            self.optim_trigger.previous_global_model = copy.deepcopy(local_model)
            return
        candidate_weights = self.optim_trigger.search_candidate_weights(local_model, proportion=0.1)
        self.optim_trigger.previous_global_model = copy.deepcopy(local_model)

        logger.info('[F3BA] Optimize Trigger:')
        self.optim_trigger.optimize_backdoor_trigger(local_model, candidate_weights, handcraft_loader)

        logger.info('[F3BA] Inject Candidate Filters:')
        diff = self.optim_trigger.inject_handcrafted_filters(local_model, candidate_weights, handcraft_loader)
        if diff is not None and self.handcraft_rnd % 3 == 1:
            logger.info('[F3BA] Rnd {}: Inject Backdoor FC'.format(self.handcraft_rnd))
            self.optim_trigger.inject_handcrafted_neurons(local_model, candidate_weights, diff, handcraft_loader)

    def train(self, local_model, train_rnd, train_loader):

        self.local_model = local_model
        self.train_loader = train_loader
        self.train_rnd = train_rnd
        raw_model = copy.deepcopy(local_model)

        optimizer = optim.SGD(
            local_model.parameters(), lr=self.lr * self.gamma ** (self.train_rnd - 1), momentum=0.9, weight_decay=1e-4
        )

        local_model.train()
        for epoch in range(1, self.local_epoch + 1):
            batch_losses = list()
            # Record Training Time
            torch.cuda.synchronize()
            start = time.time()
            for i, data in enumerate(self.train_loader):
                samples, labels = data[0].to(self.device), data[1].to(self.device)
                optimizer.zero_grad()
                loss = self.compute_blind_loss(local_model, samples, labels, does_attack=True)
                sim_factor = self.optim_trigger.model_similarity_factor
                loss = (1 - sim_factor) * loss + sim_factor * model_similarity_loss(raw_model, local_model)
                loss.backward()

                optimizer.step()
                batch_losses.append(loss.item())
            # Test time
            torch.cuda.synchronize()
            end = time.time()
            train_time = end - start
            logger.info('[F3BA] client:{} epoch:{} loss:{} time:{}'.format(
                self.client_id, epoch, np.mean(batch_losses), round(train_time, 2))
            )

    def compute_blind_loss(self, model, samples, labels, does_attack=True):
        loss_tasks = self.optim_trigger.loss_tasks
        backdoor_samples, backdoor_labels = self.optim_trigger.synthesizer.make_backdoor_batch(samples, labels, attack=does_attack)
        scale = dict()

        if len(loss_tasks) == 1:
            loss_values, grads = self.compute_all_losses_and_grads(loss_tasks, model, self.criterion, samples, labels,
                                                                   backdoor_samples, backdoor_labels, compute_grad=False)
            scale = {loss_tasks[0]: 1.0}
        else:
            if self.optim_trigger.loss_balance == 'MGDA':
                loss_values, grads = self.compute_all_losses_and_grads(loss_tasks, model, self.criterion, samples, labels,
                                                                       backdoor_samples, backdoor_labels, compute_grad=True)
                scale = MGDASolver.get_scales(grads, loss_values, self.optim_trigger.mgda_normalize, loss_tasks)
            elif self.optim_trigger.loss_balance == 'fixed':
                loss_values, grads = self.compute_all_losses_and_grads(loss_tasks, model, self.criterion, samples, labels,
                                                                       backdoor_samples, backdoor_labels, compute_grad=False)
                for task in loss_tasks:
                    scale[task] = self.optim_trigger.fixed_scales[task]
            else:
                raise ValueError(f'Please choose between `MGDA` and `fixed`')
        blind_loss = self.optim_trigger.scale_losses(loss_tasks, loss_values, scale)
        return blind_loss

    @staticmethod
    def compute_all_losses_and_grads(loss_tasks, model, criterion, samples, labels, backdoor_samples, backdoor_labels, compute_grad=True):
        grads, loss_values = dict(), dict()
        for task in loss_tasks:
            if compute_grad:
                model.zero_grad()
            if task == 'normal':
                loss_values[task], grads[task] = normal_loss(model, criterion, samples, labels, compute_grad)
            elif task == 'backdoor':
                loss_values[task], grads[task] = backdoor_loss(model, criterion, backdoor_samples, backdoor_labels, compute_grad)

        return loss_values, grads
