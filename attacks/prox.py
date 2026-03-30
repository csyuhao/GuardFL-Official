import copy
import logging

import torch
from torch import optim
from torch.nn.utils import parameters_to_vector

from attacks.base import FederatedLearningAttack
from clients.utils import estimate_wg
from models import TextBinaryClassificationModel, WordPrediction

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


class ProxAttack(FederatedLearningAttack):

    def __init__(self, **kwargs):
        super(ProxAttack, self).__init__()

        self.device = kwargs['device']
        self.aux_train_loader = kwargs['aux_train_loader']
        self.log_interval = kwargs['log_interval']
        self.criterion = kwargs['criterion']
        self.local_epoch = kwargs['local_epoch']
        self.lr = kwargs['lr']
        self.gamma = kwargs['gamma']
        self.train_rnd = 0

    def before_train(self, local_model):
        optimizer = optim.SGD(
            local_model.parameters(), lr=self.lr * self.gamma ** (self.train_rnd - 1), momentum=0.9, weight_decay=1e-4
        )
        for inner_epoch in range(1, self.local_epoch + 1):
            estimate_wg(
                local_model, self.device, self.aux_train_loader,
                optimizer, inner_epoch, log_interval=self.log_interval, criterion=self.criterion
            )
        return local_model

    def train(self, local_model, train_rnd, train_loader, **kwargs):
        self.train_rnd = train_rnd
        text_len = None

        # pre-training
        benign_model = copy.deepcopy(local_model)
        benign_model = self.before_train(benign_model)

        # training
        optimizer = optim.SGD(
            local_model.parameters(), lr=self.lr * self.gamma ** (self.train_rnd - 1), momentum=0.9, weight_decay=1e-4
        )

        local_model.train()
        for e in range(1, self.local_epoch + 1):
            for batch_idx, batch in enumerate(train_loader):
                optimizer.zero_grad()

                if isinstance(local_model, TextBinaryClassificationModel) or isinstance(local_model, WordPrediction):
                    data, text_len, target = batch[0].to(self.device), batch[1], batch[2].to(self.device)
                    output = local_model(data, text_len)
                else:
                    data, target = batch[0].to(self.device), batch[1].to(self.device)
                    output = local_model(data)

                if isinstance(local_model, WordPrediction):
                    batch_size, seq_len, _ = output.shape
                    first_index = torch.linspace(0, batch_size - 1, batch_size, dtype=torch.int64, device=self.device).reshape(-1)
                    second_index = (text_len - 2).long().reshape(-1).to(self.device)
                    output = output[first_index, second_index, :]
                    target = target[first_index, second_index]

                target = target.long()
                loss = self.criterion(output, target)
                wg_hat_vec = parameters_to_vector(list(benign_model.parameters()))
                model_vec = parameters_to_vector(list(local_model.parameters()))
                prox_term = torch.norm(wg_hat_vec - model_vec) ** 2
                loss = loss + prox_term

                loss.backward()
                optimizer.step()

                if batch_idx % self.log_interval == 0:
                    logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                        e, batch_idx * len(data), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item()
                    ))
