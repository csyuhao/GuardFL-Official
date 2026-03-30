import logging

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


class AddNoise(Defense):
    def __init__(self, stddev, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.device = None
        self.stddev = stddev

    def exec(self, client_model, *args, **kwargs):
        self.device = kwargs['device']
        vectorized_net = vectorize_net(client_model)
        gaussian_noise = torch.randn(vectorized_net.size(), device=self.device) * self.stddev
        dp_weight = vectorized_net + gaussian_noise
        load_model_weight(client_model, dp_weight)
        logger.info('Weak DP Defense: added noise of norm: {}'.format(torch.norm(gaussian_noise)))

        return None
