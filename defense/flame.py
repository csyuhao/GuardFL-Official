import copy

import hdbscan
import numpy as np
import torch

import logging

from defense.base import Defense
from defense.utils import vectorize_net

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


def no_defence_balance(params, global_parameters):
    total_num = len(params)
    sum_parameters = None
    for i in range(total_num):
        if sum_parameters is None:
            sum_parameters = {}
            for key, var in params[i].items():
                sum_parameters[key] = var.clone()
        else:
            for var in sum_parameters:
                sum_parameters[var] = sum_parameters[var] + params[i][var]
    for var in global_parameters:
        if var.split('.')[-1] == 'num_batches_tracked':
            global_parameters[var] = params[0][var]
            continue
        global_parameters[var] += (sum_parameters[var] / total_num)

    return global_parameters


class FLAME(Defense):
    """ We re-implement FLAME defense based on the original paperwork
    and the pseudo-code provided by the authors at
    https://www.usenix.org/conference/usenixsecurity22/presentation/nguyen
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def exec(self, client_models, *args, **kwargs):
        net_avg, device, g_user_indices = kwargs['net_avg'], kwargs['device'], kwargs['g_user_indices']

        cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6).to(device)
        vectorize_avg_net = vectorize_net(net_avg)

        cos_list = []
        local_model_vector_list = []
        update_vector_list = []
        for cm in client_models:
            local_model_vector_list.append(vectorize_net(cm).detach())
            update_vector_list.append((vectorize_net(cm) - vectorize_avg_net).detach())

        update_params_list = []
        avg_state_dict = net_avg.state_dict()
        for cm in client_models:
            cm_state_dict = cm.state_dict()
            update_state_dict = {}
            for key in cm_state_dict.keys():
                update_state_dict[key] = cm_state_dict[key] - avg_state_dict[key]
            update_params_list.append(update_state_dict)

        for i in range(len(local_model_vector_list)):
            cos_i = []
            for j in range(len(local_model_vector_list)):
                cos_ij = 1 - cos(local_model_vector_list[i], local_model_vector_list[j])
                cos_i.append(cos_ij.item())
            cos_list.append(cos_i)

        total_client = len(client_models)
        min_cluster_sz = int(total_client / 2 + 1)
        hb_clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_sz, min_samples=1, allow_single_cluster=True).fit(cos_list)

        benign_client = []
        norm_list = np.array([])

        max_num_in_cluster = 0
        max_cluster_index = 0
        if hb_clusterer.labels_.max() < 0:
            for i in range(len(client_models)):
                benign_client.append(i)
                norm_list = np.append(norm_list, torch.norm(update_vector_list[i], p=2).item())
        else:
            for index_cluster in range(hb_clusterer.labels_.max() + 1):
                if len(hb_clusterer.labels_[hb_clusterer.labels_ == index_cluster]) > max_num_in_cluster:
                    max_cluster_index = index_cluster
                    max_num_in_cluster = len(hb_clusterer.labels_[hb_clusterer.labels_ == index_cluster])
            for i in range(len(hb_clusterer.labels_)):
                if hb_clusterer.labels_[i] == max_cluster_index:
                    benign_client.append(i)
        for i in range(len(local_model_vector_list)):
            norm_list = np.append(norm_list, torch.norm(update_vector_list[i], p=2).item())  # no consider BN

        logger.info('Chosen benign clients IDs = {}@Num = {}'.format(
            ', '.join([str(g_user_indices[i]) for i in benign_client]), len(benign_client)
        ))

        clip_value = np.median(norm_list)
        for i in range(len(benign_client)):
            gama = clip_value / norm_list[i]
            if gama < 1:
                for key in update_params_list[benign_client[i]]:
                    if key.split('.')[-1] == 'num_batches_tracked':
                        continue
                    update_params_list[benign_client[i]][key] *= gama
        avg_state_dict = no_defence_balance([update_params_list[i] for i in benign_client], avg_state_dict)
        # add noise
        for key, var in avg_state_dict.items():
            if key.split('.')[-1] == 'num_batches_tracked':
                continue
            temp = copy.deepcopy(var)
            lambda_ = 0.001  # as specified from paper.
            temp = temp.normal_(mean=0, std=lambda_ * clip_value)
            var += temp

        aggregated_model = client_models[0]
        aggregated_model.load_state_dict(avg_state_dict)
        return [aggregated_model], [1.0]
