""" Attack Name: Little is enough
Reference:
Baruch et al., "A little is enough: Circumventing defenses for distributed learning," in NeurIPS 2019.
https://proceedings.neurips.cc/paper_files/paper/2019/file/ec1c59141046cd1866bbbcdfb6ae31d4-Paper.pdf
"""
import logging
from collections import OrderedDict
from scipy.stats import norm

import torch

from attacks.base import FederatedLearningAttack

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


def flatten_weights(weights):
    flattened_weights = []
    for weight in weights:
        flattened_weight = []
        for name in weight.keys():
            if not len(flattened_weight):
                flattened_weight = weight[name].view(-1)
            else:
                flattened_weight = torch.cat((flattened_weight, weight[name].view(-1)))
        if not len(flattened_weights):
            flattened_weights = flattened_weight[None, :]
        else:
            flattened_weights = torch.cat((flattened_weights, flattened_weight[None, :]), 0)
    return flattened_weights


def perform_model_poisoning(weights_received, poison_value):
    # Poison the received weights based on calculated poison value.
    # The "poison_value" means modifications on original weights
    for index, weight_received in enumerate(weights_received):
        start_index = 0
        for name, weight in weight_received.items():
            if weights_received[index][name].dtype == torch.int64:
                weights_received[index][name] = poison_value[start_index: start_index + len(weight.view(-1))].reshape(weight.shape).long()
            else:
                weights_received[index][name] = poison_value[start_index: start_index + len(weight.view(-1))].reshape(weight.shape)
            start_index += len(weight.view(-1))
    return weights_received


class LIEAttack(FederatedLearningAttack):

    def __init__(self, **kwargs):
        super(LIEAttack, self).__init__()
        self.attacker_list = kwargs.get('attacker_list', [])
        self.num_clients = kwargs.get('num_clients', 1)

    @staticmethod
    def lie_attack(ori_attacker_weights, ori_benign_weights, num_attackers):
        total_clients = len(ori_attacker_weights) + len(ori_benign_weights)
        attacker_weights = flatten_weights(ori_attacker_weights)
        benign_weights = flatten_weights(ori_benign_weights)

        # Calculate perturbation range
        s_value = total_clients // 2 + 1 - num_attackers
        possibility = (total_clients - num_attackers - s_value) / (total_clients - num_attackers)
        z_value = norm.cdf(possibility)

        weights_mean = torch.mean(benign_weights, dim=0)

        # Perform model poisoning
        weights_poisoned = []
        for i in range(len(attacker_weights)):
            poison_value = torch.clamp(attacker_weights[i], weights_mean - z_value, weights_mean + z_value)
            weights_poisoned.extend(perform_model_poisoning([ori_attacker_weights[i]], poison_value))
        return weights_poisoned

    @staticmethod
    def compute_weight_deltas(global_weights, attacker_weights):
        deltas = []
        for attacker_weight in attacker_weights:
            delta = OrderedDict()
            for key in global_weights.keys():
                delta[key] = attacker_weight[key] - global_weights[key]
            deltas.append(delta)
        return deltas

    def __call__(self, global_net, net_list, chosen_clients):
        benign_weights = []
        attacker_weights = []
        for idx, client_id in enumerate(chosen_clients):
            if client_id in self.attacker_list:
                attacker_weights.append(net_list[idx].state_dict())
            else:
                benign_weights.append(net_list[idx].state_dict())

        chosen_attackers = [client in self.attacker_list for client in chosen_clients]
        if sum(chosen_attackers) <= 0:
            return net_list

        weights_poisoned = self.lie_attack(attacker_weights, benign_weights, sum(chosen_attackers))
        i = 0
        for idx, client_id in enumerate(chosen_clients):
            if client_id in self.attacker_list:
                net_list[idx].load_state_dict(weights_poisoned[i])
                i += 1
        return net_list
