import logging
import time
import numpy as np
import pandas as pd
import torch
from torch import nn

from attacks import f3ba
from clients.client import AdaptiveFederatedLearningClient
from defense import GuardFL, GeoMedian
from defense.deepsight import DeepSight
from defense.fedgrad import FedGrad
from defense.flame import FLAME
from defense.foolsgold import FoolsGold
from defense.krum import Krum
from defense.rfa import RFA
from defense.rlr import RLR
from defense.fltrust import FLTrust
from defense.upperbound import UpperBound
from defense.weak_defense import AddNoise
from defense.weight_diff_clipping import WeightDiffClippingDefense
from servers.utils import flatten_model, test, calc_norm_diff, fed_avg_aggregator, get_results_filename, \
    prepare_poisoned_dataloader
from servers.base import FederatedLearningTrainer

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


class FrequencyFederatedLearningTrainer(FederatedLearningTrainer):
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

        # `Norm-Clipping` or `Norm Bound`
        self.norm_bound = arguments['norm_bound']

        # `FedGrad` defense
        self.use_trustworthy = arguments['use_trustworthy']

        # attack frequency
        self.attacking_fl_rounds = arguments['attacking_fl_rounds']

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
            self._defender = FedGrad(
                total_workers=self.num_nets, num_workers=self.part_nets_per_round, num_adv=num_adv,
                num_valid=1, instance=arguments['instance'], use_trustworthy=self.use_trustworthy
            )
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

        self.clients_list = []
        for idx in range(self.num_nets):
            self.clients_list.append(
                AdaptiveFederatedLearningClient(
                    client_id=idx, is_malicious=False, dataset=arguments['dataset'], local_epoch=arguments['local_training_period'],
                    device=arguments['device'], log_interval=arguments['log_interval'], lr=arguments['lr'], gamma=arguments['gamma'],
                    attack_method=arguments['attack_method'], attack_case=arguments['attack_case'], model_replacement=arguments['model_replacement'],
                    root_dir=arguments['root_dir'], batch_size=arguments['batch_size'], test_batch_size=arguments['test_batch_size'],
                    dataidx=arguments['net_dataidx_map'][idx], num_nets=arguments['num_nets'], poison_type=arguments['poison_type'],
                    poisoned_train_loader=arguments['poisoned_train_loader'], aux_train_loader=arguments['clean_train_loader'],
                    eps=arguments['eps'], adv_lr=arguments['adv_lr'], proj=arguments['proj'], project_frequency=arguments['project_frequency'],
                    vanilla_test_loader=arguments['vanilla_test_loader'], targeted_test_loader=arguments['targeted_test_loader'],
                    defense_method=arguments['defense_technique'], num_malicious=0, input_shape=arguments['input_shape'],
                    backdoor_label=arguments['backdoor_label'], poisoning_proportion=arguments['poisoning_proportion'],
                    mgda_normalize=arguments['mgda_normalize'], kernel_selection=arguments['kernel_selection'], model_name=self.model, pdr=arguments['pdr'],
                    vary_pdr=arguments['vary_pdr'], pdr_low=arguments['pdr_low'], pdr_high=arguments['pdr_high'], malicious_idx=-1,
                    model_obfuscation=arguments['model_obfuscation'], noise_level=arguments['noise_level']
                )
            )
        self.malicious_client = AdaptiveFederatedLearningClient(
            client_id=self.num_nets, is_malicious=True, dataset=arguments['dataset'], local_epoch=arguments['adversarial_local_training_period'],
            device=arguments['device'], log_interval=arguments['log_interval'], lr=arguments['lr'], gamma=arguments['gamma'],
            attack_method=arguments['attack_method'], attack_case=arguments['attack_case'], model_replacement=arguments['model_replacement'],
            root_dir=arguments['root_dir'], batch_size=arguments['batch_size'], test_batch_size=arguments['test_batch_size'],
            dataidx=None, num_nets=arguments['num_nets'], poison_type=arguments['poison_type'],
            poisoned_train_loader=arguments['poisoned_train_loader'], aux_train_loader=arguments['clean_train_loader'],
            eps=arguments['eps'], adv_lr=arguments['adv_lr'], proj=arguments['proj'], project_frequency=arguments['project_frequency'],
            vanilla_test_loader=arguments['vanilla_test_loader'], targeted_test_loader=arguments['targeted_test_loader'],
            defense_method=arguments['defense_technique'], num_malicious=1, input_shape=arguments['input_shape'],
            backdoor_label=arguments['backdoor_label'], poisoning_proportion=arguments['poisoning_proportion'],
            mgda_normalize=arguments['mgda_normalize'], kernel_selection=arguments['kernel_selection'], model_name=self.model, pdr=arguments['pdr'],
            vary_pdr=arguments['vary_pdr'], pdr_low=arguments['pdr_low'], pdr_high=arguments['pdr_high'], malicious_idx=0,
            model_obfuscation=arguments['model_obfuscation'], noise_level=arguments['noise_level']
        )

    def run(self, wandb_ins=None, *args, **kwargs):

        additional_logging = None
        main_task_acc, raw_task_acc, backdoor_task_acc, fl_iter_list, adv_norm_diff_list, wg_norm_list = [], [], [], [], [], []
        norm_diff_collector = []
        total_num_samples = 0
        for client_id in range(self.num_nets):
            total_num_samples += self.clients_list[client_id].get_num_dataset()

        # let's conduct multi-round training
        for flr in range(1, self.fl_round + 1):
            logger.info('##### attack fl rounds: {}'.format(self.attacking_fl_rounds))

            if self.defense_technique == 'norm-clipping-adaptive':
                norm_diff_collector = []

            if flr in self.attacking_fl_rounds:
                selected_client_indices = np.random.choice(self.num_nets - 1, size=self.part_nets_per_round, replace=False)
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
                current_clients = [self.clients_list[idx] for idx in selected_client_indices[:-1]] + [self.malicious_client]
                selected_client_indices[-1] = self.num_nets - 1
            else:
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
                current_clients = [self.clients_list[idx] for idx in selected_client_indices]

            num_data_points = [client.get_num_dataset() for client in current_clients]
            logger.info("FL round: {}, total num data points: {}, num dps poisoned: {}".format(
                flr, num_data_points, self.num_dps_poisoned_dataset
            ))

            total_num_dps_per_round = sum(num_data_points)
            net_freq = [num_data_points[i] / total_num_dps_per_round for i in range(self.part_nets_per_round)]
            if flr in self.attacking_fl_rounds:
                selected_attackers = [self.num_nets - 1]
                logger.info("Net freq: {}, FL round: {} with adversary".format(net_freq, flr))
            else:
                selected_attackers = []
                logger.info('Net freq: {}, FL round: {} without adversary'.format(net_freq, flr))

            # start the FL process
            logger.info("################## Starting fl round: {}".format(flr))
            net_list, cnt_attacker, current_adv_norm_diff_list = [], 0, []
            for idx in range(self.part_nets_per_round):
                logger.info('@@@@@@@@ Working on client (global-index): {}, which {}-th user in the current round'.format(
                    current_clients[idx].client_id, idx
                ))
                if len(selected_attackers) > 0:
                    data_ratio = total_num_dps_per_round / (self.num_dps_poisoned_dataset * len(selected_attackers))
                else:
                    data_ratio = 1.0
                local_net = current_clients[idx].train(flr, self.net_avg, data_ratio=data_ratio)
                net_list.append(local_net)
                if current_clients[idx].is_malicious:
                    # at here we can check the distance between w_normal and w_g i.e. `\|w_bad - w_g\|_2`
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
                    # at here we can check the distance between w_normal and w_g i.e. `\|w_bad - w_g\|_2`
                    # we can print the norm diff out for debugging
                    if self.defense_technique == 'norm-clipping-adaptive':
                        honest_norm_diff = calc_norm_diff(
                            gs_model=local_net, vanilla_model=self.net_avg,
                            epoch=self.aux_args['local_training_period'], fl_round=flr, mode="normal"
                        )
                        norm_diff_collector.append(honest_norm_diff)

            # MEASURE INFERENCE TIME
            start_t = time.time() * 1000

            # conduct defense here:
            if self.defense_technique == 'no-defense':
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
                delta = np.zeros((self.num_nets + 1, pytorch_total_params))
                summed_deltas = np.zeros((self.num_nets + 1, pytorch_total_params))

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
                    client_models=net_list, g_t=self.net_avg, num_dps=num_data_points,
                    input_dim=[28, 28], g_user_indices=selected_client_indices, selected_attackers=selected_attackers,
                    model_name=self.model, device=self.device
                )
            elif self.defense_technique == 'fedgrad':
                pseudo_avg_net = fed_avg_aggregator(net_list, net_freq, device=self.device, model=self.model)
                net_list, net_freq, pred_g_attacker, tpr_fedgrad, fpr_fedgrad, tnr_fedgrad, layer1_inf_time, layer2_inf_t, fedgrad_t = \
                    self._defender.exec(
                        client_models=net_list, num_dps=num_data_points, net_freq=net_freq,
                        net_avg=self.net_avg, g_user_indices=selected_client_indices, pseudo_avg_net=pseudo_avg_net,
                        round=flr, selected_attackers=selected_attackers, model_name=self.model, device=self.device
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
                    client_models=net_list, g_user_indices=selected_client_indices, net_avg=self.net_avg,
                    selected_attackers=selected_attackers, device=self.device
                )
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
                self.net_avg, net_list, net_freq, device=self.device, model=self.model
            )

            # after aggregate model
            if self.defense_technique == 'weak-dp':
                # add noise to self.net_avg
                noise_adder = AddNoise(stddev=self.aux_args['stddev'])
                noise_adder.exec(client_model=net_avg, device=self.device)

            end_full_t = time.time() * 1000
            full_inf_t = end_full_t - start_t

            v = torch.nn.utils.parameters_to_vector(net_avg.parameters())
            logger.info('############ Averaged Model : Norm {}'.format(torch.norm(v)))

            # stats global model
            calc_norm_diff(gs_model=net_avg, vanilla_model=self.net_avg, epoch=0, fl_round=flr, mode='avg')
            wg_norm = torch.norm(torch.nn.utils.parameters_to_vector(self.net_avg.parameters())).item()
            wg_norm_list.append(wg_norm)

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
            self.defense_technique, self.norm_bound, self.aux_args['prox_attack'], fixed_pool=False, model_arch=self.model, instance=self.instance
        )

        df.to_csv(results_filename, index=False)
        logger.info('Wrote accuracy results to: {}'.format(results_filename))
