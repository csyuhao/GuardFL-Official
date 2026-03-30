import copy

import numpy as np
import torch
from torch import optim, nn
import torch.utils.data as torchdata

from defense import Defense, load_model_weight
from models import TextBinaryClassificationModel, WordPrediction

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


def vectorize_net(state_dict):
    return torch.cat([state_dict[name].view(-1) for name in state_dict])


class FLTrust(Defense):
    """
    We re-implement FLTrust defense by extended the original
    work at https://github.com/zhmzm/FLAME/blob/main/utils/defense.py
    """

    def __init__(self, server_lr, local_epochs, server_loader, server_model, device, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_lr = server_lr
        self.local_epochs = local_epochs
        self.server_model = server_model
        self.device = device

        batch_size = server_loader.batch_size
        dataset = copy.deepcopy(server_loader.dataset)
        sampled_data_indices = np.random.choice(
            len(dataset), int(len(dataset) * 0.01), replace=False
        )
        sub_dataset = torch.utils.data.Subset(dataset, sampled_data_indices)
        self.server_loader = torchdata.DataLoader(
            sub_dataset,
            batch_size=batch_size, shuffle=True,
            pin_memory=server_loader.pin_memory, num_workers=server_loader.num_workers
        )

        self.optimizer = optim.SGD(
            self.server_model.parameters(),
            lr=self.server_lr, momentum=0.9, weight_decay=1e-4
        )
        self.loss_func = nn.CrossEntropyLoss()
        self.previous_model_state = copy.deepcopy(self.server_model.state_dict())

    def local_train(self):
        self.server_model.train()
        epoch_loss = []
        device = self.device
        logger.info(len(self.server_loader.dataset))
        for idx in range(self.local_epochs):
            batch_loss = []
            for batch_idx, batch in enumerate(self.server_loader):

                self.server_model.zero_grad()
                if isinstance(self.server_model, TextBinaryClassificationModel) or isinstance(self.server_model, WordPrediction):
                    data, text_len, target = batch[0].to(device), batch[1], batch[2].to(device)
                    target = target.long()
                    output = self.server_model(data, text_len)
                else:
                    data, target = batch[0].to(device), batch[1].to(device)
                    target = target.long()
                    output = self.server_model(data)

                if isinstance(self.server_model, WordPrediction):
                    batch_size, seq_len, _ = output.shape
                    output = output.reshape(batch_size * seq_len, -1)
                    target = target.reshape(batch_size * seq_len)

                loss = self.loss_func(output, target)
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))
            logger.info('Server Local Training = ', sum(batch_loss) / len(batch_loss))
        return self.server_model.state_dict(), sum(epoch_loss) / len(epoch_loss)

    @staticmethod
    def get_update(update, model):
        """ get the update weight """
        update2 = {}
        for key, var in update.items():
            update2[key] = update[key] - model[key]
        return update2

    def fltrust(self, params, central_param, global_parameters):
        FLTrustTotalScore = 0
        score_list = []
        central_param_v = vectorize_net(central_param)
        central_norm = torch.norm(central_param_v)
        cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6).cuda()
        sum_parameters = None
        for local_parameters in params:
            local_parameters_v = vectorize_net(local_parameters)
            client_cos = cos(central_param_v, local_parameters_v)
            client_cos = max(client_cos.item(), 0)
            client_clipped_value = central_norm / torch.norm(local_parameters_v)
            score_list.append(client_cos)
            FLTrustTotalScore += client_cos
            if sum_parameters is None:
                sum_parameters = {}
                for key, var in local_parameters.items():
                    sum_parameters[key] = client_cos * client_clipped_value * var.clone()
            else:
                for var in sum_parameters:
                    sum_parameters[var] = sum_parameters[var] + client_cos * client_clipped_value * local_parameters[var]
        if FLTrustTotalScore == 0:
            logger.info('[{}]'.format(', '.join([str(x) for x in score_list])))
            return global_parameters
        for var in global_parameters:
            temp = (sum_parameters[var] / FLTrustTotalScore)
            if global_parameters[var].type() != temp.type():
                temp = temp.type(global_parameters[var].type())
            if var.split('.')[-1] == 'num_batches_tracked':
                global_parameters[var] = params[0][var]
            else:
                global_parameters[var] += temp * self.server_lr
        logger.info('[{}]'.format(', '.join([str(x) for x in score_list])))
        return global_parameters

    def exec(self, client_models, *args, **kwargs):
        fltrust_norm, _ = self.local_train()
        fltrust_norm = self.get_update(fltrust_norm, self.previous_model_state)

        client_model_states = [
            self.get_update(copy.deepcopy(m.state_dict()), self.previous_model_state)
            for m in client_models
        ]
        w_glob = self.fltrust(client_model_states, fltrust_norm, self.previous_model_state)
        final_net = client_models[0]
        w_vector_glob = vectorize_net(w_glob)
        load_model_weight(final_net, w_vector_glob.to(self.device))
        self.previous_model_state = copy.deepcopy(final_net.state_dict())
        self.server_model.load_state_dict(self.previous_model_state)
        return [final_net], [1.0]
