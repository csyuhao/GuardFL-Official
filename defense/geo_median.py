import numpy as np
import torch

import logging

from defense.base import Defense
from defense.geo import geometric_median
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


class GeoMedian(Defense):
    """
    we implement the robust aggregator of Geometric Median (GM)
    https://doi.org/10.1145/3154503
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def exec(self, client_models, *args, **kwargs):
        """Computes geometric median of atoms with weights alphas using Weiszfeld's Algorithm
        """

        net_freq, maxiter, eps, ftol, device = kwargs['net_freq'], kwargs.get('maxiter'), \
            kwargs.get('eps'), kwargs.get('ftol'), kwargs.get('device')
        maxiter = 4 if maxiter is None else maxiter
        eps = 1e-5 if eps is None else eps
        ftol = 1e-6 if ftol is None else ftol
        device = torch.device('cuda') if device is None else device

        # so alphas will be the same as the net freq in our code
        alphas = np.asarray(net_freq, dtype=np.float32)
        vectorize_nets = np.array([vectorize_net(cm).detach().cpu().numpy() for cm in client_models]).astype(np.float32)
        median = geometric_median(vectorize_nets)

        aggregated_model = client_models[0]  # slicing which doesn't really matter
        load_model_weight(aggregated_model, torch.from_numpy(median.astype(np.float32)).to(device))
        neo_net_list = [aggregated_model]
        neo_net_freq = [1.0]
        return neo_net_list, neo_net_freq
