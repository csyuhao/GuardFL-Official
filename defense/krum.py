import numpy as np
import torch

from defense.base import Defense
from defense.utils import vectorize_net, load_model_weight
import logging

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


class Krum(Defense):
    """
    we implement the robust aggregator at: https://papers.nips.cc/paper/6617-machine-learning-with-adversaries-byzantine-tolerant-gradient-descent.pdf
    and we integrate both krum and multi-krum in this single class
    """

    def __init__(self, mode, num_workers, num_adv, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert (mode in ('krum', 'multi-krum'))
        self._mode = mode
        self.num_workers = num_workers
        self.s = num_adv

    def exec(self, client_models, *args, **kwargs):

        num_dps, g_user_indices, device = kwargs['num_dps'], kwargs['g_user_indices'], kwargs['device']
        vectorize_nets = [vectorize_net(cm).detach().cpu().numpy() for cm in client_models]

        neighbor_distances = []
        for i, g_i in enumerate(vectorize_nets):
            distance = []
            for j in range(i + 1, len(vectorize_nets)):
                if i != j:
                    g_j = vectorize_nets[j]
                    distance.append(float(np.linalg.norm(g_i - g_j) ** 2))  # let's change this to pytorch version
            neighbor_distances.append(distance)

        # compute scores
        nb_in_score = self.num_workers - self.s - 2
        scores = []
        for i, g_i in enumerate(vectorize_nets):
            dists = []
            for j, g_j in enumerate(vectorize_nets):
                if j == i:
                    continue
                if j < i:
                    dists.append(neighbor_distances[j][i - j - 1])
                else:
                    dists.append(neighbor_distances[i][j - i - 1])
            # alternative to top-k in pytorch and tensorflow
            topk_ind = np.argpartition(dists, nb_in_score)[:nb_in_score]
            scores.append(sum(np.take(dists, topk_ind)))

        if self._mode == 'krum':
            i_star = scores.index(min(scores))
            logger.info('@@@@ The chosen one is user: {}, which is global user: {}'.format(
                scores.index(min(scores)),
                g_user_indices[scores.index(min(scores))]
            ))
            aggregated_model = client_models[0]  # slicing which doesn't really matter
            load_model_weight(aggregated_model, torch.from_numpy(vectorize_nets[i_star]).to(device))
            neo_net_list = [aggregated_model]
            logger.info('Norm of Aggregated Model: {}'.format(
                torch.norm(torch.nn.utils.parameters_to_vector(aggregated_model.parameters())).item()
            ))
            neo_net_freq = [1.0]
            return neo_net_list, neo_net_freq
        elif self._mode == 'multi-krum':
            topk_ind = np.argpartition(scores, nb_in_score + 2)[:nb_in_score + 2]

            # we reconstruct the weighted averaging here:
            selected_num_dps = np.array(num_dps)[topk_ind]
            reconstructed_freq = [snd / sum(selected_num_dps) for snd in selected_num_dps]

            logger.info('Num data points: {}'.format(num_dps))
            logger.info('Num selected data points: {}'.format(selected_num_dps))
            logger.info('The chosen ones are users: {}, which are global users: {}'.format(
                topk_ind,
                [g_user_indices[ti] for ti in topk_ind]
            ))

            aggregated_grad = np.average(
                np.array(vectorize_nets)[topk_ind, :], weights=reconstructed_freq, axis=0
            ).astype(np.float32)

            aggregated_model = client_models[0]  # slicing which doesn't really matter
            load_model_weight(aggregated_model, torch.from_numpy(aggregated_grad).to(device))
            neo_net_list = [aggregated_model]
            neo_net_freq = [1.0]
            return neo_net_list, neo_net_freq

        raise NotImplementedError('Defense [{}] Is Not Implemented'.format(self._mode))
