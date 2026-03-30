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


def load_model_weight_diff(net, weight_diff, global_weight):
    """
    load rule: w_t + clipped(w^{local}_t - w_t)
    """
    listed_global_weight = list(global_weight.parameters())
    index_bias = 0
    for p_index, p in enumerate(net.parameters()):
        p.data = weight_diff[index_bias:index_bias + p.numel()].view(p.size()) + listed_global_weight[p_index]
        index_bias += p.numel()


class WeightDiffClippingDefense(Defense):
    def __init__(self, norm_bound, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm_bound = norm_bound

    def exec(self, client_models, *args, **kwargs):
        """
        global_model: the global model at iteration T, broadcast from the PS
        client_model: starting from `global_model`, the model on the clients after local retraining
        """
        global_model = kwargs['global_model']

        for client_model in client_models:
            vectorized_client_net = vectorize_net(client_model)
            vectorized_global_net = vectorize_net(global_model)
            vectorized_diff = vectorized_client_net - vectorized_global_net

            weight_diff_norm = torch.norm(vectorized_diff).item()
            clipped_weight_diff = vectorized_diff / max(1, weight_diff_norm / self.norm_bound)

            logger.info('Norm Weight Diff: {}, Norm Clipped Weight Diff {}'.format(
                weight_diff_norm, torch.norm(clipped_weight_diff).item()
            ))
            load_model_weight_diff(client_model, clipped_weight_diff, global_model)
        return None
