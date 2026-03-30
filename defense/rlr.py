import numpy as np
import torch

import logging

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


class RLR(Defense):
    def __init__(self, n_params, device, params, agent_data_sizes=None, writer=None, robustLR_threshold=0,
                 aggr='avg', poisoned_val_loader=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_data_sizes = agent_data_sizes
        self.args = params
        self.writer = writer
        self.n_params = n_params
        self.poisoned_val_loader = None
        self.cum_net_mov = 0
        self.device = device
        self.robustLR_threshold = robustLR_threshold

    def exec(self, client_models, *args, **kwargs):
        global_model, num_dps = kwargs['global_model'], kwargs['num_dps']
        agent_updates_dict = kwargs['agent_updates_dict'] if kwargs.get('agent_updates_dict') is not None else None
        cur_round = kwargs['cur_round'] if kwargs.get('cur_round') is not None else 0

        # adjust LR if robust LR is selected
        logger.info(f'self.args: {self.args}')
        logger.info(f"self.args['server_lr']: { float(self.args['server_lr']) }")
        lr_vector = torch.Tensor([float(self.args['server_lr'])] * self.n_params).to(self.device)
        vectorize_nets = [vectorize_net(cm).detach().cpu().numpy() for cm in client_models]
        vectorize_avg_net = vectorize_net(global_model).detach().cpu().numpy()
        local_updates = [v - vectorize_avg_net for v in vectorize_nets]

        if self.robustLR_threshold > 0:
            lr_vector = self.compute_robustLR(local_updates)

        aggregated_updates = 0
        if self.args['aggr'] == 'avg':
            aggregated_updates = self.agg_avg(local_updates, num_dps)
        elif self.args['aggr'] == 'comed':
            # TODO update for the 2 remaining func
            aggregated_updates = self.agg_comed(local_updates)
        elif self.args['aggr'] == 'sign':
            aggregated_updates = self.agg_sign(local_updates)

        if self.args['noise'] > 0:
            aggregated_updates.add_(
                torch.normal(mean=0, std=self.args['noise'] * self.args['clip'], size=(self.n_params,)).to(self.device))

        cur_global_params = vectorize_avg_net
        new_global_params = (cur_global_params + lr_vector * aggregated_updates).astype(np.float32)

        aggregated_model = client_models[0]  # slicing which doesn't really matter
        load_model_weight(aggregated_model, torch.from_numpy(new_global_params).to(self.device))
        neo_net_list = [aggregated_model]
        neo_net_freq = [1.0]
        return neo_net_list, neo_net_freq

    def compute_robustLR(self, agent_updates):
        agent_updates_sign = [np.sign(update) for update in agent_updates]
        sm_of_signs = np.abs(sum(agent_updates_sign))
        logger.info(f'sm_of_signs is: {sm_of_signs}')

        sm_of_signs[sm_of_signs < self.robustLR_threshold] = -self.args['server_lr']
        sm_of_signs[sm_of_signs >= self.robustLR_threshold] = self.args['server_lr']
        return sm_of_signs

    @staticmethod
    def agg_avg(agent_updates_dict, num_dps):
        """ classic fed avg """
        sm_updates, total_data = 0, 0
        for _id, update in enumerate(agent_updates_dict):
            n_agent_data = num_dps[_id]
            sm_updates += n_agent_data * update
            total_data += n_agent_data
        return sm_updates / total_data

    @staticmethod
    def agg_comed(agent_updates_list):
        agent_updates_col_vector = [update.view(-1, 1) for update in agent_updates_list]
        concat_col_vectors = torch.cat(agent_updates_col_vector, dim=1)
        return torch.median(concat_col_vectors, dim=1).values

    @staticmethod
    def agg_sign(agent_updates_list):
        """ aggregated majority sign update """
        agent_updates_sign = [torch.sign(update) for update in agent_updates_list]
        sm_signs = torch.sign(sum(agent_updates_sign))
        return torch.sign(sm_signs)

    def clip_updates(self, agent_updates_dict):
        for update in agent_updates_dict.values():
            l2_update = torch.norm(update, p=2)
            update.div_(max(1, l2_update / self.args['clip']))
        return

    def plot_norms(self, agent_updates_dict, cur_round, norm=2):
        """ Plotting average norm information for honest/corrupt updates """
        honest_updates, corrupt_updates = [], []
        for key in agent_updates_dict.keys():
            if key < self.args.num_corrupt:
                corrupt_updates.append(agent_updates_dict[key])
            else:
                honest_updates.append(agent_updates_dict[key])

        l2_honest_updates = [torch.norm(update, p=norm) for update in honest_updates]
        avg_l2_honest_updates = sum(l2_honest_updates) / len(l2_honest_updates)
        self.writer.add_scalar(f'Norms/Avg_Honest_L{norm}', avg_l2_honest_updates, cur_round)

        if len(corrupt_updates) > 0:
            l2_corrupt_updates = [torch.norm(update, p=norm) for update in corrupt_updates]
            avg_l2_corrupt_updates = sum(l2_corrupt_updates) / len(l2_corrupt_updates)
            self.writer.add_scalar(f'Norms/Avg_Corrupt_L{norm}', avg_l2_corrupt_updates, cur_round)
        return
