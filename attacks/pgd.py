import copy
import  logging
import torch
from torch import optim
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from attacks.base import FederatedLearningAttack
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


def train(model, device, train_loader, optimizer, epoch,
          log_interval, criterion, eps=5e-4, model_original=None, proj='l_2', project_frequency=1, adv_optimizer=None):
    """
        train function for adversary.
        NOTE: this trains only for one epoch
    """
    model.train()
    model_original = list(model_original.parameters())
    text_len = None

    for batch_idx, batch in enumerate(train_loader):
        optimizer.zero_grad()
        adv_optimizer.zero_grad()

        if isinstance(model, TextBinaryClassificationModel) or isinstance(model, WordPrediction):
            data, text_len, target = batch[0].to(device), batch[1], batch[2].to(device)
            output = model(data, text_len)
        else:
            data, target = batch[0].to(device), batch[1].to(device)
            output = model(data)

        if isinstance(model, WordPrediction):
            batch_size, seq_len, _ = output.shape
            first_index = torch.linspace(0, batch_size - 1, batch_size, dtype=torch.int64, device=device).reshape(-1)
            second_index = (text_len - 2).long().reshape(-1).to(device)
            output = output[first_index, second_index, :]
            target = target[first_index, second_index]

        target = target.long()
        loss = criterion(output, target)

        loss.backward()
        if proj == 'l_inf':
            w = list(model.parameters())
            n_layers = len(w)
            # adversarial learning rate
            eta = 0.001
            for i in range(len(w)):
                # uncomment below line to restrict proj to some layers
                if True:  # i == 6 or i == 8 or i == 10 or i == 0 or i == 18:
                    w[i].data = w[i].data - eta * w[i].grad.data
                    # projection step
                    m1 = torch.lt(torch.sub(w[i], model_original[i]), -eps)
                    m2 = torch.gt(torch.sub(w[i], model_original[i]), eps)
                    w1 = (model_original[i] - eps) * m1
                    w2 = (model_original[i] + eps) * m2
                    w3 = (w[i]) * (~(m1 + m2))
                    wf = w1 + w2 + w3
                    w[i].data = wf.data
        else:
            # do l2_projection
            adv_optimizer.step()
            w = list(model.parameters())
            w_vec = parameters_to_vector(w)
            model_original_vec = parameters_to_vector(model_original)
            # make sure you project on last iteration otherwise, high LR pushes you really far
            if (batch_idx % project_frequency == 0 or batch_idx == len(train_loader) - 1) \
                    and (torch.norm(w_vec - model_original_vec) > eps):
                # project back into norm ball
                w_proj_vec = eps * (w_vec - model_original_vec) / torch.norm(w_vec - model_original_vec) + model_original_vec
                # plug w_proj back into model
                vector_to_parameters(w_proj_vec, w)

        if batch_idx % log_interval == 0:
            logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item()
            ))


class PGDAttack(FederatedLearningAttack):

    def __init__(self, **kwargs):
        super(PGDAttack, self).__init__()

        self.device = kwargs['device']
        self.log_interval = kwargs['log_interval']
        self.criterion = kwargs['criterion']
        self.local_epoch = kwargs['local_epoch']
        self.lr = kwargs['lr']
        self.gamma = kwargs['gamma']
        self.device = kwargs['device']

        self.defense_method = kwargs['defense_method']

        self.train_rnd = 0
        self.eps = kwargs['eps']
        self.adv_lr = kwargs['adv_lr']
        self.proj = kwargs['proj'] if kwargs.get('proj') else 'l_2'
        self.project_frequency = kwargs['project_frequency'] if kwargs.get('project_frequency') else 1

    def train(self, local_model, train_rnd, train_loader, malicious):
        self.train_rnd = train_rnd
        origin_model = copy.deepcopy(local_model)

        optimizer = optim.SGD(
            local_model.parameters(), lr=self.lr * self.gamma ** (self.train_rnd - 1), momentum=0.9, weight_decay=1e-4
        )
        adv_optimizer = optim.SGD(
            local_model.parameters(), lr=self.adv_lr * self.gamma ** (train_rnd - 1), momentum=0.9, weight_decay=1e-4
        )  # looks like adversary needs same lr to hide with others

        for e in range(1, self.local_epoch + 1):

            # we always assume net index 0 is adversary
            if self.defense_method in ('krum', 'multi-krum'):
                train(local_model, self.device, train_loader, optimizer, e,
                      log_interval=self.log_interval, criterion=self.criterion, eps=self.eps * self.gamma ** (train_rnd - 1),
                      model_original=origin_model, project_frequency=self.project_frequency, adv_optimizer=adv_optimizer)
            elif self.defense_method == 'kmeans-bases':
                if train_rnd < 50:
                    train(local_model, self.device, train_loader, optimizer, e,
                          log_interval=self.log_interval, criterion=self.criterion, eps=self.eps * self.gamma ** (train_rnd - 1),
                          model_original=origin_model, project_frequency=self.project_frequency, adv_optimizer=adv_optimizer)
                else:
                    train(local_model, self.device, train_loader, optimizer, e,
                          log_interval=self.log_interval, criterion=self.criterion, eps=self.eps,
                          model_original=origin_model, project_frequency=self.project_frequency, adv_optimizer=adv_optimizer)
            else:
                train(local_model, self.device, train_loader, optimizer, e,
                      log_interval=self.log_interval, criterion=self.criterion, eps=self.eps,
                      model_original=origin_model, project_frequency=self.project_frequency, adv_optimizer=adv_optimizer)

