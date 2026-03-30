import copy
import logging
import time
import numpy as np
import pandas as pd

import torch
from torch import nn

import attacks.f3ba as f3ba
import attacks.lie_attack as lie_attack
import attacks.min_max_attack as min_sum_attack
import attacks.fang_attack as fang_attack

from defense import GuardFL, GeoMedian
from defense.deepsight import DeepSight
from defense.fedgrad import FedGrad
from defense.flame import FLAME
from defense.fltrust import FLTrust
from defense.foolsgold import FoolsGold
from defense.krum import Krum
from defense.rfa import RFA
from defense.rlr import RLR
from defense.upperbound import UpperBound
from defense.weak_defense import AddNoise
from defense.weight_diff_clipping import WeightDiffClippingDefense

from servers.utils import flatten_model, test, calc_norm_diff, fed_avg_aggregator, get_results_filename, prepare_poisoned_dataloader
from servers.base import FederatedLearningTrainer
from clients.client import AdaptiveFederatedLearningClient


try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


class FixedPoolFederatedLearningTrainer(FederatedLearningTrainer):

    def __init__(self, arguments=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.net_avg = arguments['net_avg']
        self.num_nets = arguments['num_nets']
        self.part_nets_per_round = arguments['part_nets_per_round']
        self.fl_round = arguments['fl_round']
        self.device = arguments['device']
        self.model = arguments['model_name']
        self.num_dps_poisoned_dataset = arguments['num_dps_poisoned_dataset']
        self.defense_technique = arguments['defense_technique']
        self.criterion = nn.CrossEntropyLoss()
        self.attacker_percent = arguments['attacker_percent']
        self.log_folder = arguments['log_folder']
        self.instance = arguments['instance']
        self.aux_args = arguments
        self.degree_nonIID = arguments['degree_nonIID']

        # `Norm-Clipping` or `Norm Bound`
        self.norm_bound = arguments['norm_bound']

        # `FedGrad` defense
        self.use_trustworthy = arguments['use_trustworthy']

        self.start_round = arguments['start_round']

        if arguments['attack_case'] != 'byzantine-case':
            logger.info('Poison type! {}'.format(arguments['poison_type']))

        if arguments['defense_technique'] == 'no-defense':
            self._defender = None
        elif arguments['defense_technique'] == 'norm-clipping' or arguments['defense_technique'] == 'norm-clipping-adaptive':
            self._defender = WeightDiffClippingDefense(norm_bound=arguments['norm_bound'])
        elif arguments['defense_technique'] == 'weak-dp':
            # doesn't really add noise. just clips
            self._defender = WeightDiffClippingDefense(norm_bound=arguments['norm_bound'])
        elif arguments['defense_technique'] == 'krum':
            num_adv = int(self.attacker_percent * self.part_nets_per_round)
            print(f'num_adv of Krum: {num_adv}')
            self._defender = Krum(mode='krum', num_workers=self.part_nets_per_round, num_adv=num_adv)
        elif arguments['defense_technique'] == 'multi-krum':
            num_adv = int(self.attacker_percent * self.part_nets_per_round)
            self._defender = Krum(mode='multi-krum', num_workers=self.part_nets_per_round, num_adv=num_adv)
        elif arguments['defense_technique'] == 'rfa':
            self._defender = RFA()
        elif arguments['defense_technique'] == 'fedgrad':
            num_adv = int(self.attacker_percent * self.part_nets_per_round)
            self._defender = FedGrad(total_workers=self.num_nets, num_workers=self.part_nets_per_round, num_adv=num_adv,
                                     num_valid=1, instance=arguments['instance'], use_trustworthy=self.use_trustworthy)
        elif arguments['defense_technique'] == 'upper-bound':
            self._defender = UpperBound()
        elif arguments['defense_technique'] == 'rlr':
            pytorch_total_params = sum(p.numel() for p in self.net_avg.parameters())
            args_rlr = {
                'aggr': 'avg',
                'noise': 0,
                'clip': 0,
                'server_lr': arguments['lr'],
            }
            theta = int(arguments['part_nets_per_round'] * self.attacker_percent) + 1
            self._defender = RLR(
                n_params=pytorch_total_params, device=self.device, params=args_rlr, robustLR_threshold=theta
            )
        elif arguments['defense_technique'] == 'flame':
            self._defender = FLAME()
        elif arguments['defense_technique'] == 'deepsight':
            self._defender = DeepSight(model_name=self.model, test_batch_size=arguments['test_batch_size'])
            print(f'defender: DeepSight')
        elif arguments['defense_technique'] == 'foolsgold':
            pytorch_total_params = sum(p.numel() for p in self.net_avg.parameters())
            n_classes = 10
            if arguments['dataset'] in ('mnist', 'emnist', 'cifar10'):
                n_classes = 10
            elif arguments['dataset'] == 'sentiment140':
                n_classes = 2
            elif arguments['dataset'] == 'reddit':
                n_classes = 49999
            self._defender = FoolsGold(
                num_clients=self.part_nets_per_round, num_classes=n_classes, num_features=pytorch_total_params
            )
        elif arguments['defense_technique'] == 'guardfl':
            self._defender = GuardFL(
                n_clients=self.num_nets, kappa1=arguments['kappa1'], kappa2=arguments['kappa2'], kappa3=arguments['kappa3'],
                kappa4=arguments['kappa4'], optimizer=arguments['optimizer'], epochs_pretrain=arguments['epochs_pretrain'],
                epochs_cluster=arguments['epochs_cluster'], lr_pretrain=arguments['lr_pretrain'], lr_cluster=arguments['lr_cluster'],
                beta1=arguments['beta1'], beta2=arguments['beta2'], alpha1=arguments['alpha1'], alpha2=arguments['alpha2'],
                activation=arguments['activation']
            )
        elif arguments['defense_technique'] == 'geo_median':
            self._defender = GeoMedian()
        elif arguments['defense_technique'] == 'fltrust':
            self._defender = FLTrust(
                server_lr=0.4, local_epochs=arguments['local_training_period'],
                server_loader=arguments['vanilla_test_loader'], server_model=copy.deepcopy(self.net_avg), device=self.device
            )
        else:
            NotImplementedError('Unsupported defense method !')

        # initialize malicious clients
        self.num_malicious = int(self.num_nets * self.attacker_percent)
        self.__attacker_pool = np.random.choice(self.num_nets, self.num_malicious, replace=False)
        self.clients_list = []
        self.aux_clients_list = []              # Just for randomness attack
        malicious_idx = -1

        num_attack_methods = len(arguments['attack_method'].split('|'))
        attack_methods = arguments['attack_method'].split('|')

        for idx in range(self.num_nets):
            is_malicious = idx in self.__attacker_pool
            if is_malicious:
                malicious_idx += 1
            local_epoch = arguments['adversarial_local_training_period'] if is_malicious else arguments['local_training_period']

            attack_method = attack_methods[malicious_idx % num_attack_methods]

            if num_attack_methods > 1 and is_malicious:
                if attack_method == 'prox':
                    arguments['prox_attack'] = True
                    arguments['model_replacement'] = True
                elif attack_method == 'pgd':
                    arguments['prox_attack'] = False
                    arguments['model_replacement'] = False
                elif attack_method == 'black-box':
                    arguments['prox_attack'] = False
                    arguments['model_replacement'] = True
                logger.info('Attacker Id = {}@Attacker Method = {}'.format(idx, attack_method))

            self.clients_list.append(
                AdaptiveFederatedLearningClient(
                    client_id=idx, is_malicious=is_malicious, dataset=arguments['dataset'], local_epoch=local_epoch,
                    device=arguments['device'], log_interval=arguments['log_interval'], lr=arguments['lr'], gamma=arguments['gamma'],
                    attack_method=attack_method, attack_case=arguments['attack_case'], model_replacement=arguments['model_replacement'],
                    root_dir=arguments['root_dir'], batch_size=arguments['batch_size'], test_batch_size=arguments['test_batch_size'],
                    dataidx=arguments['net_dataidx_map'][idx], num_nets=arguments['num_nets'], poison_type=arguments['poison_type'],
                    poisoned_train_loader=arguments['poisoned_train_loader'], aux_train_loader=arguments['clean_train_loader'],
                    eps=arguments['eps'], adv_lr=arguments['adv_lr'], proj=arguments['proj'], project_frequency=arguments['project_frequency'],
                    vanilla_test_loader=arguments['vanilla_test_loader'], targeted_test_loader=arguments['targeted_test_loader'],
                    defense_method=arguments['defense_technique'], num_malicious=self.num_malicious, input_shape=arguments['input_shape'],
                    backdoor_label=arguments['backdoor_label'], poisoning_proportion=arguments['poisoning_proportion'],
                    mgda_normalize=arguments['mgda_normalize'], kernel_selection=arguments['kernel_selection'], model_name=self.model,
                    pdr=arguments['pdr'], vary_pdr=arguments['vary_pdr'], pdr_low=arguments['pdr_low'], pdr_high=arguments['pdr_high'],
                    malicious_idx=malicious_idx, model_obfuscation=arguments['model_obfuscation'], noise_level=arguments['noise_level']
                )
            )

            if self.aux_args['randomness_attack'] and is_malicious:
                self.aux_clients_list.append(
                    AdaptiveFederatedLearningClient(
                        client_id=idx, is_malicious=False, dataset=arguments['dataset'], local_epoch=local_epoch,
                        device=arguments['device'], log_interval=arguments['log_interval'], lr=arguments['lr'], gamma=arguments['gamma'],
                        attack_method=arguments['attack_method'], attack_case=arguments['attack_case'],
                        model_replacement=arguments['model_replacement'],
                        root_dir=arguments['root_dir'], batch_size=arguments['batch_size'], test_batch_size=arguments['test_batch_size'],
                        dataidx=arguments['net_dataidx_map'][idx], num_nets=arguments['num_nets'], poison_type=arguments['poison_type'],
                        poisoned_train_loader=arguments['poisoned_train_loader'], aux_train_loader=arguments['clean_train_loader'],
                        eps=arguments['eps'], adv_lr=arguments['adv_lr'], proj=arguments['proj'], project_frequency=arguments['project_frequency'],
                        vanilla_test_loader=arguments['vanilla_test_loader'], targeted_test_loader=arguments['targeted_test_loader'],
                        defense_method=arguments['defense_technique'], num_malicious=self.num_malicious, input_shape=arguments['input_shape'],
                        backdoor_label=arguments['backdoor_label'], poisoning_proportion=arguments['poisoning_proportion'],
                        mgda_normalize=arguments['mgda_normalize'], kernel_selection=arguments['kernel_selection'], model_name=self.model,
                        pdr=arguments['pdr'], vary_pdr=arguments['vary_pdr'], pdr_low=arguments['pdr_low'], pdr_high=arguments['pdr_high'],
                        malicious_idx=malicious_idx, model_obfuscation=arguments['model_obfuscation'], noise_level=arguments['noise_level']
                    )
                )
            elif self.aux_args['randomness_attack'] and not is_malicious:
                self.aux_clients_list.append(None)

        self.attacker = None
        if arguments['attack_method'] == 'lie-attack':
            self.attacker = lie_attack.LIEAttack(attacker_list=self.__attacker_pool, num_clients=self.num_nets)
        elif arguments['attack_method'] == 'min-max-attack':
            self.attacker = min_sum_attack.MinMaxAttack(attacker_list=self.__attacker_pool, num_clients=self.num_nets, device=self.device)
        elif arguments['attack_method'] == 'fang-attack':
            self.attacker = fang_attack.FangAttack(attacker_list=self.__attacker_pool, num_clients=self.num_nets, device=self.device)

    def run(self, wandb_ins=None, *args, **kwargs):

        additional_logging = None
        main_task_acc, raw_task_acc, backdoor_task_acc, fl_iter_list, adv_norm_diff_list, wg_norm_list = [], [], [], [], [], []
        norm_diff_collector = []
        total_num_samples = 0
        for client_id in range(self.num_nets):
            total_num_samples += self.clients_list[client_id].get_num_dataset()

        # let's conduct multi-round training
        for flr in range(1, self.fl_round + 1):

            if self.defense_technique == 'norm-clipping-adaptive':
                norm_diff_collector = []

            # randomly select participating clients
            selected_client_indices = np.random.choice(self.num_nets, size=self.part_nets_per_round, replace=False)
            if self.aux_args['simulate_real']:
                low_num_client = self.part_nets_per_round - int(self.part_nets_per_round * self.aux_args['client_drop_rate'])
                high_num_client = self.part_nets_per_round + int(self.part_nets_per_round * self.aux_args['client_drop_rate'])
                if low_num_client <= 0:
                    low_num_client = 1
                if high_num_client > self.num_nets:
                    high_num_client = self.num_nets
                num_clients = np.random.randint(low_num_client, high_num_client + 1)
                selected_client_indices = np.random.choice(
                    self.num_nets, size=int(num_clients), replace=False
                )
                self.part_nets_per_round = num_clients

            if self.aux_args['randomness_attack']:
                selected_attackers = [idx for idx in selected_client_indices if idx in self.__attacker_pool]
                logger.info('\n\nOriginal Selected Attackers in FL iteration-{}: {}'.format(flr, selected_attackers))

                # randomness attack
                data = np.array([0, 1])
                prob = np.array([1.0 - self.aux_args['attack_prob'], self.aux_args['attack_prob']])
                n_select_attacks, current_clients = [], []

                for client_id in selected_client_indices:
                    if self.aux_clients_list[client_id] is None:
                        current_clients.append(self.clients_list[client_id])
                    else:
                        sample = np.random.choice(a=data, size=1, replace=True, p=prob)[0]
                        if sample == 0:
                            current_clients.append(self.aux_clients_list[client_id])
                        else:
                            current_clients.append(self.clients_list[client_id])
                            n_select_attacks.append(client_id)

                logger.info('\n\nFiltered Selected Attackers in FL iteration-{}: {}'.format(flr, n_select_attacks))
                selected_attackers = n_select_attacks
            else:
                selected_attackers = [idx for idx in selected_client_indices if idx in self.__attacker_pool]
                current_clients = [self.clients_list[idx] for idx in selected_client_indices]
                logger.info('\n\nSelected Attackers in FL iteration-{}: {}'.format(flr, selected_attackers))

            # stats datasets
            num_data_points = []
            for client_id in selected_client_indices:
                num_data_points.append(self.clients_list[client_id].get_num_dataset())
            total_num_dps_per_round = sum(num_data_points)
            total_num_poison_per_round = sum([self.clients_list[client_id].get_num_dataset() for client_id in selected_attackers])
            net_freq = [num_data_points[i] / total_num_dps_per_round for i in range(self.part_nets_per_round)]
            logger.info('Net freq: {}, FL round: {} with adversary'.format(
                ', '.join(['{:.2f}'.format(freq) for freq in net_freq]),
                flr
            ))

            # First we update the local updates of each client in this training round
            logger.info('################## Starting fl round: {}'.format(flr))
            net_list, cnt_attacker, current_adv_norm_diff_list = [], 0, []
            for idx in range(self.part_nets_per_round):
                logger.info('@@@@@@@@ Working on client (global-index): {}, which {}-th user in the current round'.format(
                    current_clients[idx].client_id, idx
                ))
                if len(selected_attackers) > 0:
                    data_ratio = total_num_dps_per_round / total_num_poison_per_round
                else:
                    data_ratio = 1.0
                local_net = current_clients[idx].train(flr, self.net_avg, data_ratio=data_ratio)
                net_list.append(local_net)
                if current_clients[idx].is_malicious:
                    # at here, we can check the distance between w_normal and w_g i.e. `\|w_bad - w_g\|_2`
                    # we can print the norm diff out for debugging
                    cnt_attacker += 1
                    adv_norm_diff = calc_norm_diff(
                        gs_model=local_net, vanilla_model=self.net_avg,
                        epoch=self.aux_args['adversarial_local_training_period'], fl_round=flr, mode='bad'
                    )
                    current_adv_norm_diff_list.append(adv_norm_diff)

                    if self.defense_technique == 'norm-clipping-adaptive':
                        norm_diff_collector.append(adv_norm_diff)
                else:
                    # at here, we can check the distance between w_normal and w_g i.e. `\|w_bad - w_g\|_2`
                    # we can print the norm diff out for debugging
                    if self.defense_technique == 'norm-clipping-adaptive':
                        honest_norm_diff = calc_norm_diff(
                            gs_model=local_net, vanilla_model=self.net_avg,
                            epoch=self.aux_args['local_training_period'], fl_round=flr, mode="normal"
                        )
                        norm_diff_collector.append(honest_norm_diff)

            # after local training periods
            if self.attacker is not None and len(self.__attacker_pool) > 0:
                net_list = self.attacker(self.net_avg, net_list, selected_client_indices)

            # MEASURE INFERENCE TIME
            start_t = time.time() * 1000
            # conduct defense here:
            if flr < self.start_round or self.defense_technique == 'no-defense':
                pass
            elif self.defense_technique == 'norm-clipping':
                self._defender.exec(client_models=net_list, global_model=self.net_avg)
            elif self.defense_technique == 'norm-clipping-adaptive':
                # we will need to adapt the norm diff first before the norm diff clipping
                logger.info("#### Let's Look at the Nom Diff Collector : {} ....; Mean: {}".format(
                    norm_diff_collector, np.mean(norm_diff_collector)
                ))
                self._defender.norm_bound = np.mean(norm_diff_collector)
                self._defender.exec(client_models=net_list, global_model=self.net_avg)
            elif self.defense_technique == 'weak-dp':
                # this guy is just going to clip norm. No noise added here
                self._defender.exec(client_models=net_list, global_model=self.net_avg)
            elif self.defense_technique == 'krum':
                net_list, net_freq = self._defender.exec(
                    client_models=net_list, num_dps=num_data_points, g_user_indices=selected_client_indices, device=self.device
                )
            elif self.defense_technique == 'multi-krum':
                net_list, net_freq = self._defender.exec(
                    client_models=net_list, num_dps=num_data_points, g_user_indices=selected_client_indices, device=self.device
                )
            elif self.defense_technique == 'rfa':
                net_list, net_freq = self._defender.exec(
                    client_models=net_list, net_freq=net_freq, maxiter=500, eps=1e-5, ftol=1e-7, device=self.device
                )
            elif self.defense_technique == 'flame':
                net_list, net_freq = self._defender.exec(
                    client_models=net_list, net_avg=self.net_avg, device=self.device, g_user_indices=selected_client_indices
                )
            elif self.defense_technique == 'foolsgold':
                flatten_net_avg = flatten_model(self.net_avg)
                pytorch_total_params = sum(p.numel() for p in self.net_avg.parameters())
                delta = np.zeros((self.num_nets, pytorch_total_params))
                summed_deltas = np.zeros((self.num_nets, pytorch_total_params))

                for net_idx, global_client_indx in enumerate(selected_client_indices):
                    flatten_local_model = flatten_model(net_list[net_idx])
                    local_update = flatten_local_model - flatten_net_avg
                    local_update = local_update.detach().cpu().numpy()
                    delta[global_client_indx, :] = local_update
                    # normalize delta
                    if np.linalg.norm(delta[global_client_indx, :]) > 1:
                        delta[global_client_indx, :] = delta[global_client_indx, :] / np.linalg.norm(delta[global_client_indx, :])
                # Track the total vector from each individual clients
                summed_deltas[selected_client_indices, :] = summed_deltas[selected_client_indices, :] + delta[selected_client_indices, :]

                net_list, net_freq = self._defender.exec(
                    client_models=net_list, delta=delta[selected_client_indices, :],
                    summed_deltas=summed_deltas[selected_client_indices, :], net_avg=self.net_avg, r=flr, device=self.device
                )

            elif self.defense_technique == 'deepsight':
                net_list, net_freq = self._defender.exec(
                    client_models=net_list, g_t=self.net_avg, num_dps=num_data_points, input_dim=[28, 28],
                    g_user_indices=selected_client_indices, selected_attackers=selected_attackers, model_name=self.model, device=self.device
                )

            elif self.defense_technique == 'fedgrad':
                # additional information tpr_fedgrad, fpr_fedgrad, tnr_fedgrad
                pseudo_avg_net = fed_avg_aggregator(self.net_avg, net_list, net_freq, device=self.device, model=self.model, dataset=self.aux_args['dataset'])
                net_list, net_freq, pred_g_attacker, tpr_fedgrad, fpr_fedgrad, tnr_fedgrad, layer1_inf_time, layer2_inf_t, fedgrad_t = self._defender.exec(
                    client_models=net_list, num_dps=num_data_points, net_freq=net_freq, net_avg=self.net_avg,
                    g_user_indices=selected_client_indices, pseudo_avg_net=pseudo_avg_net, round=flr,
                    selected_attackers=selected_attackers, model_name=self.model, device=self.device
                )
                print(f'tpr_fedgrad, fpr_fedgrad: {tpr_fedgrad}, {fpr_fedgrad}')
                print('Selected Attackers in FL iteration-{}: {}'.format(flr, selected_attackers))
                print('Predicted Attackers in FL iteration-{}: {}'.format(flr, pred_g_attacker))

                additional_logging = {
                    'tpr_fedgrad': tpr_fedgrad,
                    'fpr_fedgrad': fpr_fedgrad,
                    'tnr_fedgrad': tnr_fedgrad,
                    'layer1_inf_time': layer1_inf_time,
                    'layer2_inf_t': layer2_inf_t,
                    'fedgrad_t': fedgrad_t,
                }

            elif self.defense_technique == 'rlr':
                net_list, net_freq = self._defender.exec(
                    client_models=net_list, num_dps=num_data_points, global_model=self.net_avg
                )
            elif self.defense_technique == 'guardfl':
                net_list, net_freq = self._defender.exec(
                    client_models=net_list,  g_user_indices=selected_client_indices,
                    net_avg=self.net_avg, selected_attackers=selected_attackers, device=self.device)
            elif self.defense_technique == 'geo_median':
                net_list, net_freq = self._defender.exec(
                    client_models=net_list, net_freq=net_freq,
                    maxiter=4, eps=1e-5, ftol=1e-7, device=self.device
                )
            elif self.defense_technique == 'fltrust':
                net_list, net_freq = self._defender.exec(client_models=net_list)
            else:
                NotImplementedError('Unsupported defense method !')

            end_t = time.time() * 1000
            ref_time = end_t - start_t  # For whole defenses

            # after local training periods
            net_avg = fed_avg_aggregator(
                self.net_avg, net_list, net_freq, device=self.device, model=self.model, dataset=self.aux_args['dataset']
            )

            # after aggregate model
            if self.defense_technique == 'weak-dp':
                # add noise to self.net_avg
                noise_adder = AddNoise(stddev=self.aux_args['stddev'])
                noise_adder.exec(client_model=net_avg, device=self.device)

            end_full_t = time.time() * 1000
            full_inf_t = end_full_t - start_t

            # stats global model
            calc_norm_diff(gs_model=net_avg, vanilla_model=self.net_avg, epoch=0, fl_round=flr, mode='avg')
            wg_norm = torch.norm(torch.nn.utils.parameters_to_vector(self.net_avg.parameters())).item()

            self.net_avg = net_avg
            logger.info('Measuring the accuracy of the averaged global model, FL round: {} ...'.format(flr))
            if self.aux_args['attack_method'] == 'f3ba':
                overall_acc, raw_acc = f3ba.test(
                    self.clients_list, self.net_avg, self.device, self.aux_args['vanilla_test_loader'],
                    criterion=self.criterion, mode='raw-task', dataset=self.aux_args['dataset']
                )
                backdoor_acc, _ = f3ba.test(
                    self.clients_list, self.net_avg, self.device, self.aux_args['targeted_test_loader'],
                    criterion=self.criterion, mode='targeted-task', dataset=self.aux_args['dataset']
                )
            elif self.aux_args['attack_method'] == 'dba':
                overall_acc, raw_acc = test(
                    self.net_avg, self.device, self.aux_args['vanilla_test_loader'],
                    criterion=self.criterion, mode='raw-task', dataset=self.aux_args['dataset'], poison_type=self.aux_args['poison_type']
                )
                targeted_test_loader = prepare_poisoned_dataloader(
                    self.aux_args['dataset'], self.aux_args['targeted_test_loader'], self.aux_args['pdr'], mode='test'
                )
                backdoor_acc, _ = test(
                    self.net_avg, self.device, targeted_test_loader,
                    criterion=self.criterion, mode='targeted-task', dataset=self.aux_args['dataset'], poison_type=self.aux_args['poison_type']
                )
            elif self.aux_args['attack_method'] in ('min-max-attack', 'fang-attack'):
                overall_acc, raw_acc = test(
                    self.net_avg, self.device, self.aux_args['vanilla_test_loader'],
                    criterion=self.criterion, mode='raw-task', dataset=self.aux_args['dataset'], poison_type=self.aux_args['poison_type']
                )
                backdoor_acc = 0.
            else:
                overall_acc, raw_acc = test(
                    self.net_avg, self.device, self.aux_args['vanilla_test_loader'],
                    criterion=self.criterion, mode='raw-task', dataset=self.aux_args['dataset'], poison_type=self.aux_args['poison_type']
                )
                backdoor_acc, _ = test(
                    self.net_avg, self.device, self.aux_args['targeted_test_loader'],
                    criterion=self.criterion, mode='targeted-task', dataset=self.aux_args['dataset'], poison_type=self.aux_args['poison_type']
                )

            fl_iter_list.append(flr)
            main_task_acc.append(overall_acc)
            raw_task_acc.append(raw_acc)
            backdoor_task_acc.append(backdoor_acc)
            wg_norm_list.append(wg_norm)

            adv_norm_diff = 1.0 * sum(current_adv_norm_diff_list) / len(current_adv_norm_diff_list) if len(current_adv_norm_diff_list) else 0
            adv_norm_diff_list.append(adv_norm_diff)

            if wandb_ins:
                wandb_logging = {
                    'fl_iter': flr,
                    'main_task_acc': overall_acc,
                    'backdoor_acc': backdoor_acc,
                    'raw_task_acc': raw_acc,
                    'adv_norm_diff': adv_norm_diff,
                    'wg_norm': wg_norm,
                    'cnt_attackers': cnt_attacker,
                    'ref_time': ref_time,
                    'full_inf_t': full_inf_t,
                }
                if additional_logging is not None:
                    wandb_ins.log({'general': wandb_logging, 'additional': additional_logging})
                else:
                    wandb_ins.log({'general': wandb_logging})

        df = pd.DataFrame(
            {
                'fl_iter': fl_iter_list,
                'main_task_acc': main_task_acc,
                'backdoor_acc': backdoor_task_acc,
                'raw_task_acc': raw_task_acc,
                'adv_norm_diff': adv_norm_diff_list,
                'wg_norm': wg_norm_list
            }
        )

        if self.aux_args['poison_type'] == 'ardis':
            # add a row showing initial accuracies
            df1 = pd.DataFrame(
                {
                    'fl_iter': [0], 'main_task_acc': [88], 'backdoor_acc': [11], 'raw_task_acc': [0], 'adv_norm_diff': [0], 'wg_norm': [0]
                }
            )
            df = pd.concat([df1, df])

        results_filename = get_results_filename(
            self.aux_args['poison_type'], self.aux_args['attack_method'], self.aux_args['model_replacement'], self.aux_args['project_frequency'],
            self.defense_technique, self.norm_bound, self.aux_args['prox_attack'], fixed_pool=True, model_arch=self.model, instance=self.instance
        )
        df.to_csv(results_filename, index=False)

        logger.info('Wrote accuracy results to: {}'.format(results_filename))

        # Save model
        # torch.save(self.net_avg.state_dict(), './checkpoint/{}_{}_{:.2f}.pt'.format(
        #     self.aux_args['dataset'], self.aux_args['model_name'].lower(), self.degree_nonIID
        # ))

        # torch.save(self.net_avg.state_dict(), './checkpoint/{}_{}_cls-unbalance_{:.2f}.pt'.format(
        #     self.aux_args['dataset'], self.aux_args['model_name'].lower(), self.degree_nonIID
        # ))
