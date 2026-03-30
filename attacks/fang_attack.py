""" Attack: Fang's attack
Reference:
Fang et al., "Local Model Poisoning Attacks to Byzantine-Robust Federated Learning," in Proceedings of USENIX Security Symposium, 2020.
https://arxiv.org/pdf/1911.11815.pdf
"""
import logging
import numpy as np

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


def compute_lambda(benign_weights, global_model_last_round, num_attackers):
    """Compute the lambda value for fang's attack."""
    distances = []
    num_benign_clients, d = benign_weights.shape  # impractical, not sure how many benign clients are included.

    for idx, weight in enumerate(benign_weights):
        distance = torch.norm((benign_weights - weight), dim=1)
        distance[idx] = 1000.
        distances = (distance[None, :] if not len(distances) else torch.cat((distances, distance[None, :]), 0))

    distances = torch.sort(distances, dim=1)[0]
    scores = torch.sum(distances[:, :num_benign_clients - 2], dim=1)
    score_min = torch.min(scores)

    # Calculate lambda
    term_1 = score_min / ((num_benign_clients - num_attackers - 1) * np.sqrt(d))
    max_wre_dist = torch.max(torch.norm((benign_weights - global_model_last_round), dim=1)) / np.sqrt(d)
    lambda_value = term_1 + max_wre_dist
    return lambda_value


def multi_krum(poisoned_weights, num_attackers, multi_k=False):
    """multi krum defence method in secure server aggregation"""
    neighbor_distances = []
    num_models = len(poisoned_weights)
    for i in range(num_models):
        distance = []
        for j in range(i + 1, num_models):
            if i != j:
                distance.append(float(np.linalg.norm(poisoned_weights[i].detach().cpu() - poisoned_weights[j].detach().cpu()) ** 2))
        neighbor_distances.append(distance)

    # compute scores
    nb_in_score = num_models - num_attackers - 2
    scores = []
    for i in range(num_models):
        dists = []
        for j in range(num_models):
            if j == i:
                continue
            if j < i:
                dists.append(neighbor_distances[j][i - j - 1])
            else:
                dists.append(neighbor_distances[i][j - i - 1])
        # alternative to top-k in pytorch and tensorflow
        topk_ind = np.argpartition(dists, nb_in_score)[:nb_in_score]
        scores.append(sum(np.take(dists, topk_ind)))
    i_star = scores.index(min(scores))
    if multi_k:
        topk_ind = np.argpartition(scores, nb_in_score + 2)[:nb_in_score + 2]
        net_avg = torch.mean(poisoned_weights[topk_ind], dim=0, keepdim=True)
        return net_avg, topk_ind
    return poisoned_weights[i_star: i_star + 1], i_star


class FangAttack(FederatedLearningAttack):

    def __init__(self, **kwargs):
        super(FangAttack, self).__init__()
        self.attacker_list = kwargs.get('attacker_list', [])
        self.num_clients = kwargs.get('num_clients', 1)
        self.device = kwargs.get('device', 'cpu')

    @staticmethod
    def fang_attack(ori_attacker_weights, ori_benign_weights, global_weights, num_attackers):

        benign_weights = flatten_weights(ori_benign_weights)
        global_model_last_round = flatten_weights([global_weights])[0]

        weights_avg = torch.mean(benign_weights, 0)
        lambda_value = compute_lambda(
            benign_weights, global_model_last_round, num_attackers
        )

        # Search for lambda and calculate the poison value
        threshold = 1e-5
        lambda_decay = 0.5
        deviation = torch.sign(weights_avg - global_model_last_round)
        w1_prime = None

        while lambda_value > threshold:
            w1_prime = global_model_last_round - lambda_value * deviation
            w_prime = torch.stack([w1_prime] * num_attackers)
            poison_values = torch.cat((w_prime, benign_weights), 0)

            weights_avg, krum_candidate = multi_krum(
                poison_values, num_attackers, multi_k=True
            )

            if np.min(krum_candidate) < num_attackers:
                # Perform model poisoning
                w1_prime = global_model_last_round - lambda_value * deviation
                weights_poisoned = perform_model_poisoning(ori_attacker_weights, w1_prime)
                return weights_poisoned
            else:
                w1_prime = None

            lambda_value *= lambda_decay

        if w1_prime is None:
            w1_prime = global_model_last_round - lambda_value * deviation

        # perform model poisoning
        weights_poisoned = perform_model_poisoning(ori_attacker_weights, w1_prime)
        return weights_poisoned

    def __call__(self, global_net, net_list, chosen_clients):
        benign_weights, attacker_weights = [], []
        for idx, client_id in enumerate(chosen_clients):
            if client_id in self.attacker_list:
                attacker_weights.append(net_list[idx].state_dict())
            else:
                benign_weights.append(net_list[idx].state_dict())
        global_weights = global_net.state_dict()

        chosen_attackers = [client in self.attacker_list for client in chosen_clients]
        if sum(chosen_attackers) <= 0:
            return net_list

        weights_poisoned = self.fang_attack(attacker_weights, benign_weights, global_weights, sum(chosen_attackers))
        i = 0
        for idx, client_id in enumerate(chosen_clients):
            if client_id in self.attacker_list:
                net_list[idx].load_state_dict(weights_poisoned[i])
                i += 1
        return net_list
