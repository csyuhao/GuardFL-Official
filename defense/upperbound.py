import logging

import numpy as np
import torch

from defense.base import Defense
from defense.utils import vectorize_net, load_model_weight

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


class UpperBound(Defense):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def exec(self, client_models, *args, **kwargs):
        num_dps, attacker_idxs, g_user_indices = kwargs['num_dps'], kwargs['attacker_idxs'], kwargs['g_user_indices']
        device = kwargs['device'] if kwargs.get('device') is not None else torch.device('cuda')

        # GET KRUM VECTOR
        vectorize_nets = [vectorize_net(cm).detach().cpu().numpy() for cm in client_models]

        selected_idxs = [idx for idx in range(len(client_models)) if idx not in attacker_idxs]
        logger.info('selected_idxs: ', selected_idxs)
        selected_num_dps = np.array(num_dps)[selected_idxs]
        reconstructed_freq = [snd / sum(selected_num_dps) for snd in selected_num_dps]
        logger.info('Num data points: {}'.format(num_dps))
        logger.info('Num selected data points: {}'.format(selected_num_dps))
        vectorize_nets = np.asarray(vectorize_nets)[selected_idxs]

        aggregated_grad = np.average(vectorize_nets, weights=reconstructed_freq, axis=0).astype(np.float32)

        aggregated_model = client_models[0]  # slicing which doesn't really matter
        load_model_weight(aggregated_model, torch.from_numpy(aggregated_grad).to(device))
        neo_net_list = [aggregated_model]
        neo_net_freq = [1.0]

        return neo_net_list, neo_net_freq
