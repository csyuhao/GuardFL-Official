import copy
import logging

import torch
from torch import optim, nn

import attacks.f3ba as f3ba
from attacks.adattack import Adattack
from attacks.pgd import PGDAttack
from attacks.prox import ProxAttack
from clients.base import FederatedLearningClient
from clients.utils import prepare_dataloader, train, test, prepare_poisoned_dataloader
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


def rtn_target_class(dataset, poison_type):
    target_class = 0
    if dataset in ('mnist', 'emnist'):
        target_class = 7
    elif dataset == 'cifar10':
        if poison_type in ('howto', 'greencar-neo'):
            target_class = 2
        else:
            target_class = 9
    elif dataset == 'sentiment140':
        target_class = 0
    elif dataset == 'reddit':
        target_class = 42266
    return target_class


class AdaptiveFederatedLearningClient(FederatedLearningClient):

    def __init__(self, **kwargs):
        super(AdaptiveFederatedLearningClient, self).__init__()

        self.targeted_test_loader = None
        self.vanilla_test_loader = None
        self.client_id = kwargs['client_id']
        self.is_malicious = kwargs['is_malicious']
        self.dataset = kwargs['dataset']
        self.local_epoch = kwargs['local_epoch']
        self.device = kwargs['device']
        self.train_rnd = 0
        self.log_interval = kwargs['log_interval']
        self.lr = kwargs['lr']
        self.gamma = kwargs['gamma']
        self.aux_args = kwargs
        self.poison_type = kwargs.get('poison_type')

        # A benign clients should not have self.attack_method
        self.attack_method = kwargs['attack_method'] if self.is_malicious else None

        # attack-case in ['normal-case', 'edge-case' and 'almost-edge-case']
        self.attack_case = kwargs['attack_case']

        self.model_replacement = kwargs['model_replacement']

        self.poisoned_train_loader = kwargs['poisoned_train_loader']
        self.benign_train_loader = kwargs['aux_train_loader']
        self.total_participants = kwargs.get('total_participants')
        self.target_class = rtn_target_class(self.dataset, self.poison_type)

        if not self.is_malicious or (self.is_malicious and self.attack_case == 'byzantine-case'):
            self.train_loader = prepare_dataloader(
                root_dir=kwargs['root_dir'], attack_case=self.attack_case, dataset_name=self.dataset,
                batch_size=kwargs['batch_size'], test_batch_size=kwargs['test_batch_size'], dataidxs=kwargs['dataidx'],
                global_user_idx=kwargs['client_id'], num_nets=kwargs['num_nets'], poison_type=kwargs['poison_type']
            )
        else:
            if self.attack_method != 'dba':
                if kwargs['vary_pdr'] is False:
                    self.train_loader = kwargs['poisoned_train_loader']
                else:
                    self.train_loader = kwargs['poisoned_train_loader'][kwargs['malicious_idx']]
            else:
                if kwargs['vary_pdr'] is False:
                    self.train_loader = prepare_poisoned_dataloader(
                        self.client_id, self.dataset, kwargs['poisoned_train_loader'], kwargs['pdr'], mode='train'
                    )
                else:
                    self.train_loader = prepare_poisoned_dataloader(
                        self.client_id, self.dataset, kwargs['poisoned_train_loader'][kwargs['malicious_idx']], kwargs['pdr'], mode='train',
                        pdr_low=kwargs['pdr_low'], pdr_high=kwargs['pdr_high']
                    )
        self.criterion = nn.CrossEntropyLoss()

        self.attacker = None
        if self.is_malicious:
            self.attacker = self.initial_attack_method()

    def initial_attack_method(self):
        attacker = None
        if self.attack_method == 'prox':
            attacker = ProxAttack(
                device=self.device, aux_train_loader=self.aux_args['aux_train_loader'], log_interval=self.log_interval,
                criterion=self.criterion, local_epoch=self.local_epoch, lr=self.lr, gamma=self.gamma
            )
        elif self.attack_method == 'pgd':
            attacker = PGDAttack(
                device=self.device, log_interval=self.log_interval, criterion=self.criterion, local_epoch=self.local_epoch,
                lr=self.lr, gamma=self.gamma, eps=self.aux_args['eps'], adv_lr=self.aux_args['adv_lr'], proj=self.aux_args['proj'],
                project_frequency=self.aux_args['project_frequency'], defense_method=self.aux_args['defense_method']
            )
        elif self.attack_method == 'f3ba':
            attacker = f3ba.F3BA(
                num_malicious=self.aux_args['num_malicious'], input_shape=self.aux_args['input_shape'], device=self.device,
                dataset_name=self.aux_args['dataset'], backdoor_label=self.aux_args['backdoor_label'],
                poisoning_proportion=self.aux_args['poisoning_proportion'], mgda_normalize=self.aux_args['mgda_normalize'],
                kernel_selection=self.aux_args['kernel_selection'], batch_size=self.aux_args['batch_size'], model_name=self.aux_args['model_name'],
                local_epoch=self.local_epoch, targeted_test_loader=self.aux_args['targeted_test_loader'], criterion=self.criterion, lr=self.lr,
                gamma=self.gamma, client_id=self.client_id
            )
        elif self.attack_method == 'thrdfed':
            attacker = ThrdFed(
                task=self.dataset, folder_path=self.aux_args['tmp_folder_path'],
                fl_number_of_adversaries=self.aux_args['num_malicious'], fl_adv_group_size=self.aux_args['adv_group_size'],
                noise_mask_alpha=self.aux_args['noise_mask_alpha'], fl_weight_scale=self.aux_args['weight_scale'],
                fl_local_epochs=self.local_epoch, benign_train_loader=self.benign_train_loader, poisoned_train_loader=self.poisoned_train_loader,
                optimizer=self.aux_args['optimizer'], lr=self.lr, decay=self.gamma, momentum=self.aux_args['momentum'],
                backdoor_label=self.target_class, fl_num_neurons=self.aux_args['num_neurons'], lagrange_step=self.aux_args['lagrange_step'],
                device=self.device, fl_total_participants=self.total_participants, client_id=self.client_id,
                malicious_client_list=self.aux_args['malicious_client_list']
            )
        elif self.attack_method == 'adattack':
            attacker = Adattack(
                device=self.device, log_interval=self.log_interval, criterion=self.criterion, local_epoch=self.local_epoch,
                lr=self.lr, gamma=self.gamma, eps=self.aux_args['eps'], adv_lr=self.aux_args['adv_lr'], proj=self.aux_args['proj'],
                project_frequency=self.aux_args['project_frequency'], defense_method=self.aux_args['defense_method'], dataset=self.dataset
            )

        if self.attack_method == 'dba':
            self.targeted_test_loader = prepare_poisoned_dataloader(
                self.client_id, self.dataset, self.aux_args['targeted_test_loader'], self.aux_args['pdr'], mode='test'
            )
        else:
            self.targeted_test_loader = self.aux_args['targeted_test_loader']
        self.vanilla_test_loader = self.aux_args['vanilla_test_loader']
        return attacker

    def train(self, train_rnd, local_model, **kwargs):
        self.train_rnd = train_rnd

        local_model = copy.deepcopy(local_model)
        optimizer = optim.SGD(
            local_model.parameters(), lr=self.lr * self.gamma ** (self.train_rnd - 1), momentum=0.9, weight_decay=1e-4
        )

        for param_group in optimizer.param_groups:
            logger.info('Effective lr in FL round: {} is {}'.format(self.train_rnd, param_group['lr']))

        if not self.is_malicious or self.attack_method in ('blackbox', 'dba', 'lie-attack', 'min-max-attack', 'fang-attack'):

            for e in range(1, self.local_epoch + 1):
                train(local_model, self.device, self.train_loader,
                      optimizer, e, log_interval=self.log_interval, criterion=self.criterion, malicious=self.is_malicious)

            if self.attack_method in ('blackbox', 'dba', 'lie-attack'):
                test(local_model, self.device, self.vanilla_test_loader,
                     criterion=self.criterion, mode='raw-task', dataset=self.dataset, poison_type=self.aux_args['poison_type'])
                test(local_model, self.device, self.targeted_test_loader,
                     criterion=self.criterion, mode='targeted-task', dataset=self.dataset, poison_type=self.aux_args['poison_type'])

        else:
            origin_local_model = copy.deepcopy(local_model)
            if self.attack_method == 'pgd' and train_rnd <= 1:
                for e in range(1, self.local_epoch + 1):
                    train(local_model, self.device, self.train_loader,
                          optimizer, e, log_interval=self.log_interval, criterion=self.criterion, malicious=self.is_malicious)
            else:
                if isinstance(self.attacker, f3ba.F3BA):
                    self.attacker.handcraft_trigger(local_model)
                    self.attacker.train(local_model, train_rnd, self.train_loader)
                # elif isinstance(self.attacker, ThrdFed):
                #     local_model = self.attacker.train(local_model, train_rnd)
                else:
                    self.attacker.train(local_model, train_rnd, self.train_loader, malicious=self.is_malicious)

            if isinstance(self.attacker, f3ba.F3BA):
                f3ba.test(
                    [self], local_model, self.device, self.vanilla_test_loader, criterion=self.criterion, mode='raw-task', dataset=self.dataset
                )
                f3ba.test(
                    [self], local_model, self.device, self.targeted_test_loader, criterion=self.criterion, mode='targeted-task', dataset=self.dataset
                )
            else:
                test(local_model, self.device, self.vanilla_test_loader,
                     criterion=self.criterion, mode='raw-task', dataset=self.dataset, poison_type=self.aux_args['poison_type'])
                test(local_model, self.device, self.targeted_test_loader,
                     criterion=self.criterion, mode='targeted-task', dataset=self.dataset, poison_type=self.aux_args['poison_type'])

            # if model_replacement scale models
            if self.model_replacement:
                v = torch.nn.utils.parameters_to_vector(local_model.parameters())
                logger.info('Attacker before scaling : Norm = {:.4f}'.format(torch.norm(v)))
                for idx, (param1, param2) in enumerate(zip(local_model.parameters(), origin_local_model.parameters())):
                    param1.data = (param1.data - param2.data) * kwargs['data_ratio'] + param2.data
                v = torch.nn.utils.parameters_to_vector(local_model.parameters())
                logger.info('Attacker after scaling : Norm = {:.4f}'.format(torch.norm(v)))

        if self.is_malicious and self.aux_args['model_obfuscation'] is True:
            vectorized_net = vectorize_net(local_model)
            gaussian_noise = torch.randn(vectorized_net.size(), device=self.device) * self.aux_args['noise_level']
            noise_weight = vectorized_net + gaussian_noise
            load_model_weight(local_model, noise_weight)

        return local_model

    def get_num_dataset(self):
        return len(self.train_loader.dataset)
