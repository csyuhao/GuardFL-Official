""" Attack: Min-Sum
Reference:
Shejwalkar et al., “Manipulating the Byzantine: Optimizing model poisoning attacks and defenses for federated learning,” in Proceedings of 28th Annual Network and Distributed System Security Symposium (NDSS), 2021
https://www.ndss-symposium.org/ndss-paper/manipulating-the-byzantine-optimizing-model-poisoning-attacks-and-defenses-for-federated-learning/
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
                weights_received[index][name] += poison_value[start_index: start_index + len(weight.view(-1))].reshape(weight.shape).long()
            else:
                weights_received[index][name] += poison_value[start_index: start_index + len(weight.view(-1))].reshape(weight.shape)
            start_index += len(weight.view(-1))
    return weights_received


class MinMaxAttack(FederatedLearningAttack):

    def __init__(self, **kwargs):
        super(MinMaxAttack, self).__init__()
        self.attacker_list = kwargs.get('attacker_list', [])
        self.num_clients = kwargs.get('num_clients', 1)
        self.device = kwargs.get('device', 'cpu')

    def min_max_attack(self, ori_benign_deltas, ori_malicious_deltas, global_weights, num_attackers, dev_type="unit_vec"):
        benign_deltas = flatten_weights(ori_benign_deltas)
        malicious_deltas = flatten_weights(ori_malicious_deltas)
        deltas = torch.cat([benign_deltas, malicious_deltas], 0)
        num_clients = len(benign_deltas) + num_attackers

        benign_delta_avg = torch.mean(benign_deltas, 0)

        # Generate perturbation vectors (Inverse unit vector by default)
        if dev_type == "unit_vec":
            # Inverse unit vector
            perturbation_vector = benign_delta_avg / torch.norm(benign_delta_avg)
        elif dev_type == "sign":
            # Inverse sign
            perturbation_vector = torch.sign(benign_delta_avg)
        elif dev_type == "std":
            # Inverse standard deviation
            perturbation_vector = torch.std(benign_delta_avg, 0)

        # Calculate the maximal squared distances of benign update from the other benign updates
        max_distance = torch.tensor([0], device=self.device)
        for i in range(num_clients):
            for j in range(i + 1, num_clients):
                max_distance = torch.max(max_distance, torch.norm(deltas[i] - deltas[j]) ** 2)

        # Search for lambda
        lambda_value = 10000.0
        threshold = 1e-5
        lambda_step = lambda_value
        lambda_succ = 0

        while abs(lambda_succ - lambda_value) > threshold:
            poison_value = benign_delta_avg - lambda_value * perturbation_vector
            distance = torch.norm((deltas - poison_value), dim=1) ** 2
            max_d = torch.max(distance)

            if max_d <= max_distance:
                lambda_succ = lambda_value
                lambda_value = lambda_value + lambda_step / 2
            else:
                lambda_value = lambda_value - lambda_step / 2

            lambda_step = lambda_step / 2
        poison_value = -1 * lambda_succ * perturbation_vector

        # perform model poisoning
        poisoned_delta = perform_model_poisoning(ori_malicious_deltas, poison_value)
        weights_poisoned = self.compute_weights(global_weights, poisoned_delta)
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

    @staticmethod
    def compute_weights(global_weights, attacker_deltas):
        deltas = []
        for attacker_delta in attacker_deltas:
            delta = OrderedDict()
            for key in global_weights.keys():
                delta[key] = attacker_delta[key] + global_weights[key]
            deltas.append(delta)
        return deltas

    def __call__(self, global_net, net_list, chosen_clients):
        benign_weights, attacker_weights = [], []
        for idx, client_id in enumerate(chosen_clients):
            if client_id in self.attacker_list:
                attacker_weights.append(net_list[idx].state_dict())
            else:
                benign_weights.append(net_list[idx].state_dict())
        global_weights = global_net.state_dict()

        benign_deltas = self.compute_weight_deltas(global_weights, benign_weights)
        malicious_deltas = self.compute_weight_deltas(global_weights, attacker_weights)
        chosen_attackers = [client in self.attacker_list for client in chosen_clients]
        if sum(chosen_attackers) <= 0:
            return net_list

        weights_poisoned = self.min_max_attack(benign_deltas, malicious_deltas, global_weights, sum(chosen_attackers))
        i = 0
        for idx, client_id in enumerate(chosen_clients):
            if client_id in self.attacker_list:
                net_list[idx].load_state_dict(weights_poisoned[i])
                i += 1
        return net_list
