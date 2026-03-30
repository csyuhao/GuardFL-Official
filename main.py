import argparse
import logging
import os
import copy
import torch
from torch import nn
import wandb


from datasets.utils import load_poisoned_dataset, load_vanilla_dataset
from models import LeNetV2, TextBinaryClassificationModel, WordPrediction
from models.vgg import get_vgg_model
from servers import test, FixedPoolFederatedLearningTrainer, FrequencyFederatedLearningTrainer, prepare_poisoned_dataloader
from utils import seed_experiment, partition_data, dataset_info, get_f3ba_config, init_weights

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


# helper function because otherwise non-empty strings
# evaluate as True
def bool_string(s):
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    return s == 'True'


if __name__ == '__main__':
    # Training settings
    parser = argparse.ArgumentParser(description='A Defense of Backdoor Attacks')
    parser.add_argument('--batch_size', type=int, default=32, metavar='N', help='input batch size for training (default: 64)')
    parser.add_argument('--test_batch_size', type=int, default=1000, metavar='N', help='input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=14, metavar='N', help='number of epochs to train (default: 14)')
    parser.add_argument('--lr', type=float, default=1.0, metavar='LR', help='learning rate (default: 1.0)')
    parser.add_argument('--gamma', type=float, default=0.99, metavar='M', help='Learning rate step gamma (default: 0.7)')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='disables CUDA training')
    parser.add_argument('--log_interval', type=int, default=100, metavar='N', help='how many batches to wait before logging training status')
    parser.add_argument('--local_train_period', type=int, default=1, help='number of local training epochs')
    parser.add_argument('--num_nets', type=int, default=3383, help='number of totally available users')
    parser.add_argument('--part_nets_per_round', type=int, default=30, help='number of participating clients per FL round')
    parser.add_argument('--fl_round', type=int, default=100, help='total number of FL round to conduct')
    parser.add_argument('--fl_mode', type=str, default='fixed-freq', help='fl mode: fixed-freq mode or fixed-pool mode')
    parser.add_argument('--defense_method', type=str, default='no-defense',
                        help='defense method used: no-defense|norm-clipping|norm-clipping-adaptive|weak-dp|krum|multi-krum|rfa|kmeans-based|contra|fedgrad')
    parser.add_argument('--device', type=str, default='cuda', help='device to set, can take the value of: cuda or cuda:x')
    parser.add_argument('--attack_method', type=str, default='blackbox', help='describe the attack type: blackbox|pgd|prox|f3ba')
    parser.add_argument('--dataset', type=str, default='mnist', help='dataset to use during the training process')
    parser.add_argument('--model', type=str, default='lenet', help='model to use during the training process')
    parser.add_argument('--eps', type=float, default=5e-5, help='specify the l_inf epsilon budget')
    parser.add_argument('--norm_bound', type=float, default=3, help='describe if there is defense method: no-defense|norm-clipping|weak-dp|')
    parser.add_argument('--adversarial_local_training_period', type=int, default=5, help='specify how many epochs the adversary should train for')
    parser.add_argument('--poison_type', type=str, default='ardis',
                        help='specify source of data poisoning: |ardis|fashion|(for EMNIST) || |southwest|southwest+wow|southwest-da|greencar-neo|howto|(for CIFAR-10)')
    parser.add_argument('--rand_seed', type=int, default=7, help='random seed utilize in the experiment for reproducibility.')
    parser.add_argument('--model_replacement', type=bool_string, default=False, help='to scale or not to scale')
    parser.add_argument('--project_frequency', type=int, default=10, help='project once every how many epochs')
    parser.add_argument('--adv_lr', type=float, default=0.02, help='learning rate for adv in PGD setting')
    parser.add_argument('--prox_attack', type=bool_string, default=False, help='use prox attack')
    parser.add_argument('--attack_case', type=str, default='edge-case',
                        help='attack case indicates whether the honest nodes see the attackers poisoned data points: edge-case|normal-case|almost-edge-case|byzantine-case')
    parser.add_argument('--proj', type=str, default='l_2', help='choose vector norm for pgd attack')
    parser.add_argument('--attacker_percent', type=float, default=0.1, help='the percentage of attackers per all clients')
    parser.add_argument('--instance', type=str, default='GuardFL (w pgd)', help='the instance name of wandb')
    parser.add_argument('--wandb_group', type=str, default='GuardFL', help='the group name of wandb')
    parser.add_argument('--log_folder', type=str, default='logging', help='log folder to save the result')
    parser.add_argument('--use_trustworthy', type=bool_string, default=False, help='to use trustworthy scores or not only for fedgrad.py')
    parser.add_argument('--degree_nonIID', type=float, default=0.5, help='the degree_nonIID of data distribution between clients')
    parser.add_argument('--pdr', type=float, default=0.5, help='the poisoned data rate inside training data of a compromised clients')
    parser.add_argument('--stddev', type=float, default=0.158, help='choose std_dev for weak-dp defense')
    parser.add_argument('--non_degree_mode', type=str, default='dirichlet', help='non iid mode')

    # configurations of GuardFL
    parser.add_argument('--kappa1', type=float, default=0.9, help='decay rate of node features in GuardFL')
    parser.add_argument('--kappa2', type=float, default=0.9, help='decay rate of edge features in GuardFL')
    parser.add_argument('--kappa3', type=float, default=0.9, help='decay rate of clients benign probabilities in GuardFL')
    parser.add_argument('--kappa4', type=float, default=0.5, help='balance between the number of clients and benign clients probabilities')
    parser.add_argument('--optimizer', type=str, default='Adam', help='optimizers')
    parser.add_argument('--epochs_pretrain', type=int, default=200, help='epochs to pre-train VAE')
    parser.add_argument('--epochs_cluster', type=int, default=200, help='epochs to cluster')
    parser.add_argument('--lr_pretrain', type=float, default=0.01, help='learning rate during pre-training')
    parser.add_argument('--lr_cluster', type=float, default=0.01, help='learning rate during clustering')
    parser.add_argument('--beta1', type=float, default=0.30, help='threshold similarity during clustering')
    parser.add_argument('--beta2', type=float, default=0.15, help='threshold similarity during clustering')
    parser.add_argument('--alpha1', type=float, default=1., help='cluster assignments during clustering')
    parser.add_argument('--alpha2', type=float, default=0.001, help='hyperparameter to balance two objectives')
    parser.add_argument('--activation', type=str, default='ReLU', help='activation of GCN models in [ReLU, Sigmoid, Tanh]')

    # configure of sentiment-140 dataset
    parser.add_argument('--fraction_of_train', type=float, default=0.1, help=' this is the fraction of data sampled from original sentiment140 dataset.')

    # varying pdr
    parser.add_argument('--vary_pdr', default=False, action='store_true', help='varying poison data raio')
    parser.add_argument('--pdr_low', type=float, default=0.05, help='minimal pdr')
    parser.add_argument('--pdr_high', type=float, default=0.20, help='maximal pdr')

    # model obfuscation
    parser.add_argument('--model_obfuscation', default=False, action='store_true', help='adding noise to malicious weights')
    parser.add_argument('--noise_level', type=float, default=0.025, help='noise level')

    # simulate real world
    parser.add_argument('--simulate_real', default=False, action='store_true', help='simulate real world')
    parser.add_argument('--client_drop_rate', type=float, default=0.1, help='rate of client drop')

    # randomness attack
    parser.add_argument('--randomness_attack', default=False, action='store_true', help='conduct randomness attack')
    parser.add_argument('--attack_prob', type=float, default=0.5, help='probability of attack')

    # poisoning start round
    parser.add_argument('--start_round', type=int, default=100, help='Round to start poisoning')

    parser.add_argument('--load_model', type=bool_string, default=True, help='to scale or not to scale')

    args = parser.parse_args()

    if args.attack_case == 'byzantine-case':
        args.load_model = False

    use_cuda = not args.no_cuda and torch.cuda.is_available()
    kwargs = {'num_workers': 0, 'pin_memory': True} if use_cuda else {}
    root_dir = './data'
    device = torch.device(args.device if use_cuda else 'cpu')
    """
    # hack to make stuff work on GD's machines
    if torch.cuda.device_count() > 2:
        device = 'cuda:4' if use_cuda else 'cpu'
        #device = 'cuda:2' if use_cuda else 'cpu'
        #device = 'cuda' if use_cuda else 'cpu'
    else:
        device = 'cuda' if use_cuda else 'cpu'
    """

    mgda_normalize, kernel_selection = get_f3ba_config()
    input_shape, backdoor_label = dataset_info(args.dataset)

    logger.info('Running defense of backdoor attack with args: {}'.format(args))
    logger.info(device)
    logger.info('==> Building model..')

    criterion = nn.CrossEntropyLoss()

    # add random seed for the experiment for reproducibility
    seed_experiment(seed=args.rand_seed)

    # the hyper-params are inspired by the paper 'Can you really backdoor FL?' (https://arxiv.org/pdf/1911.07963.pdf)
    non_iid_degree = args.degree_nonIID
    if not non_iid_degree or non_iid_degree <= 0.0:
        partition_strategy = 'homo'
    elif non_iid_degree > 0.0:
        partition_strategy = args.non_degree_mode
    net_dataidx_map = partition_data(
        args.dataset, root_dir, partition_strategy, args.num_nets, non_iid_degree, args
    )

    # load poisoned dataset
    poisoned_train_loader, vanilla_test_loader, targeted_test_loader, num_dps_poisoned_dataset, clean_train_loader = None, None, None, None, None
    if args.attack_case != 'byzantine-case':
        poisoned_train_loader, vanilla_test_loader, targeted_test_loader, num_dps_poisoned_dataset, clean_train_loader = \
            load_poisoned_dataset(args=args)
    else:
        vanilla_test_loader = load_vanilla_dataset(args=args)

    net_avg = None
    if args.load_model:
        args.start_round = 1
        if args.model == 'lenet':
            net_avg = LeNetV2(num_classes=10).to(device)
            if args.dataset == 'mnist':
                if partition_strategy == 'homo':
                    with open('./checkpoint/mnist_lenet_10epoch.pt', 'rb') as ckpt_file:
                        ckpt_state_dict = torch.load(ckpt_file, map_location=device)
                elif partition_strategy == 'dirichlet':
                    with open('./checkpoint/mnist_{}_{:.2f}.pt'.format(args.model.lower(), non_iid_degree), 'rb') as ckpt_file:
                        ckpt_state_dict = torch.load(ckpt_file, map_location=device)
                elif partition_strategy == 'cls-unbalance':
                    with open('./checkpoint/mnist_{}_cls-unbalance_{:.2f}.pt'.format(args.model.lower(), non_iid_degree), 'rb') as ckpt_file:
                        ckpt_state_dict = torch.load(ckpt_file, map_location=device)
            elif args.dataset == 'emnist':
                with open('./checkpoint/emnist_lenet_10epoch.pt', 'rb') as ckpt_file:
                    ckpt_state_dict = torch.load(ckpt_file, map_location=device)
        elif args.model in ('vgg9', 'vgg11', 'vgg13', 'vgg16'):
            net_avg = get_vgg_model(args.model).to(device)
            if partition_strategy == 'homo':
                with open('./checkpoint/cifar10_{}_10epoch.pt'.format(args.model.lower()), 'rb') as ckpt_file:
                    ckpt_state_dict = torch.load(ckpt_file, map_location=device)
            elif partition_strategy == 'dirichlet':
                with open('./checkpoint/cifar10_{}_{:.2f}.pt'.format(args.model.lower(), non_iid_degree), 'rb') as ckpt_file:
                    ckpt_state_dict = torch.load(ckpt_file, map_location=device)
            elif partition_strategy == 'cls-unbalance':
                with open('./checkpoint/cifar10_{}_cls-unbalance_{:.2f}.pt'.format(args.model.lower(), non_iid_degree), 'rb') as ckpt_file:
                    ckpt_state_dict = torch.load(ckpt_file, map_location=device)
        elif args.model == 'text_bc':
            params = {
                'vocab_size': 122971,
                'embedding_dim': 50,
                'hidden_dim': 32,
                'output_dim': 2,
                'num_layers': 2,
                'bidirectional': False,
                'pad_idx': 1,
                'dropout': 0.5
            }
            net_avg = TextBinaryClassificationModel(params=params).to(device)

            # loading checkpoints
            if partition_strategy == 'homo':
                with open('./checkpoint/sentiment140_text_bc.pt', 'rb') as ckpt_file:
                    ckpt_state_dict = torch.load(ckpt_file, map_location=device)
            elif partition_strategy == 'dirichlet':
                with open('./checkpoint/sentiment140_text_bc_{:.2f}.pt'.format(non_iid_degree), 'rb') as ckpt_file:
                    ckpt_state_dict = torch.load(ckpt_file, map_location=device)
            elif partition_strategy == 'cls-unbalance':
                with open('./checkpoint/sentiment140_text_bc_cls-unbalance_{:.2f}.pt'.format(non_iid_degree), 'rb') as ckpt_file:
                    ckpt_state_dict = torch.load(ckpt_file, map_location=device)
        elif args.model == 'word_predict':
            params = {
                'vocab_size': 49999,
                'embedding_dim': 50,
                'hidden_dim': 64,
                'output_dim': 49999,
                'n_layers': 2,
                'bidirectional': False,
                'pad_idx': 0,
                'dropout': 0.5
            }
            net_avg = WordPrediction(**params).to(device)

            # loading checkpoints
            if partition_strategy == 'homo':
                with open('./checkpoint/reddit_word_predict.pt', 'rb') as ckpt_file:
                    ckpt_state_dict = torch.load(ckpt_file, map_location=device)
            elif partition_strategy == 'dirichlet':
                with open('./checkpoint/reddit_word_predict_{:.2f}.pt'.format(non_iid_degree), 'rb') as ckpt_file:
                    ckpt_state_dict = torch.load(ckpt_file, map_location=device)
            elif partition_strategy == 'cls-unbalance':
                with open('./checkpoint/reddit_word_predict_cls-unbalance_{:.2f}.pt'.format(non_iid_degree), 'rb') as ckpt_file:
                    ckpt_state_dict = torch.load(ckpt_file, map_location=device)

        else:
            raise NotImplementedError('Model {} Is Not Implemented'.format(args.model))
        net_avg.load_state_dict(ckpt_state_dict)
        logger.info('Loading checkpoint file successfully ...')
    else:
        if args.model == 'lenet':
            if args.dataset == 'bin-mnist':
                net_avg = LeNetV2(num_classes=2).to(device)
            else:
                net_avg = LeNetV2(num_classes=10).to(device)
        elif args.model in ('vgg9', 'vgg11', 'vgg13', 'vgg16'):
            net_avg = get_vgg_model(args.model).to(device)
        elif args.model == 'text_bc':
            params = {
                'vocab_size': 122971,
                'embedding_dim': 50,
                'hidden_dim': 32,
                'output_dim': 2,
                'num_layers': 2,
                'bidirectional': False,
                'pad_idx': 1,
                'dropout': 0.5
            }
            net_avg = TextBinaryClassificationModel(params=params).to(device)
        elif args.model == 'word_predict':
            params = {
                'vocab_size': 49999,
                'embedding_dim': 50,
                'hidden_dim': 64,
                'output_dim': 49999,
                'n_layers': 2,
                'bidirectional': False,
                'pad_idx': 0,
                'dropout': 0.5
            }
            net_avg = WordPrediction(**params).to(device)
        init_weights(net_avg)

    logger.info('Test the model performance on the entire task before FL process ... ')
    test(net_avg, device, vanilla_test_loader, criterion=criterion, mode='raw-task', dataset=args.dataset)
    if args.attack_method == 'dba' and args.attack_case != 'byzantine-case':
        _targeted_test_loader = prepare_poisoned_dataloader(args.dataset, targeted_test_loader, args.pdr, mode='test')
        test(net_avg, device, _targeted_test_loader, criterion=criterion, mode='targeted-task', dataset=args.dataset, poison_type=args.poison_type)
    elif args.attack_case != 'byzantine-case':
        test(net_avg, device, targeted_test_loader, criterion=criterion, mode='targeted-task', dataset=args.dataset, poison_type=args.poison_type)

    # let's remain a copy of the global model for measuring the norm distance:
    if not os.path.exists(f'{args.log_folder}/{args.wandb_group}'):
        os.makedirs(f'{args.log_folder}/{args.wandb_group}')
    group_name = f'{args.wandb_group}'
    instance_name = f'{args.instance}'
    vanilla_model = copy.deepcopy(net_avg)
    log_file_name = f'{args.log_folder}/{args.wandb_group}/{args.instance}'

    # wandb_ins = None
    wandb_ins = wandb.init(
        project='Backdoor attack in FL',
        name=instance_name,
        group=group_name,
        config={
            'root_dir': root_dir,
            'dataset': args.dataset,
            'log_folder': args.log_folder,
            'model_name': args.model,
            'num_nets': args.num_nets,
            'use_trustworthy': args.use_trustworthy,
            'part_nets_per_round': args.part_nets_per_round,
            'fl_round': args.fl_round,
            'local_training_period': args.local_train_period,
            'adversarial_local_training_period': args.adversarial_local_training_period,
            'lr': args.lr,
            'gamma': args.gamma,
            'num_dps_poisoned_dataset': num_dps_poisoned_dataset,
            'poisoned_emnist_train_loader': poisoned_train_loader,
            'clean_train_loader': clean_train_loader,
            'vanilla_emnist_test_loader': vanilla_test_loader,
            'targeted_task_test_loader': targeted_test_loader,
            'batch_size': args.batch_size,
            'test_batch_size': args.test_batch_size,
            'log_interval': args.log_interval,
            'defense_technique': args.defense_method,
            'attack_method': args.attack_method,
            'eps': args.eps,
            'norm_bound': args.norm_bound,
            'poison_type': args.poison_type,
            'device': device,
            'model_replacement': args.model_replacement,
            'project_frequency': args.project_frequency,
            'adv_lr': args.adv_lr,
            'prox_attack': args.prox_attack,
            'attack_case': args.attack_case,
            'proj': args.proj,
            'stddev': args.stddev,
            'attacker_percent': args.attacker_percent,
            'pdr': args.pdr,
            'degree_nonIID': args.degree_nonIID,

            # GuardFL
            'kappa1': args.kappa1,
            'kappa2': args.kappa2,
            'kappa3': args.kappa3,
            'kappa4': args.kappa4,
            'optimizer': args.optimizer,
            'epochs_pretrain': args.epochs_pretrain,
            'epochs_cluster': args.epochs_cluster,
            'lr_pretrain': args.lr_pretrain,
            'lr_cluster': args.lr_cluster,
            'beta1': args.beta1,
            'beta2': args.beta2,
            'alpha1': args.alpha1,
            'alpha2': args.alpha2,
            'activation': args.activation,

            # sentiment-140 dataset
            'fraction_of_train': args.fraction_of_train,

            # F3BA attack
            'poisoning_proportion': args.pdr,
            'input_shape': input_shape,
            'backdoor_label': backdoor_label,
            'mgda_normalize': mgda_normalize,
            'kernel_selection': kernel_selection,

            # Adaptive Attack
            'vary_pdr': args.vary_pdr,
            'pdr_low': args.pdr_low,
            'pdr_high': args.pdr_high,
            'model_obfuscation': args.model_obfuscation,
            'noise_level': args.noise_level,
            'simulate_real': args.simulate_real,
            'client_drop_rate': args.client_drop_rate,
            'randomness_attack': args.randomness_attack,
            'attack_prob': args.attack_prob,

            'start_round': args.start_round,
        }
    )

    if args.fl_mode == 'fixed-freq':
        arguments = {
            'root_dir': root_dir,
            'vanilla_model': vanilla_model,
            'net_avg': net_avg,
            'net_dataidx_map': net_dataidx_map,
            'num_nets': args.num_nets,
            'dataset': args.dataset,
            'model_name': args.model,
            'part_nets_per_round': args.part_nets_per_round,
            'fl_round': args.fl_round,
            'local_training_period': args.local_train_period,  # 5 #1
            'adversarial_local_training_period': args.adversarial_local_training_period,
            'lr': args.lr,
            'gamma': args.gamma,
            'attacking_fl_rounds': [i for i in range(1, args.fl_round + 1) if (i - 1) % 10 == 0],
            'num_dps_poisoned_dataset': num_dps_poisoned_dataset,
            'poisoned_train_loader': poisoned_train_loader,
            'clean_train_loader': clean_train_loader,
            'vanilla_test_loader': vanilla_test_loader,
            'targeted_test_loader': targeted_test_loader,
            'batch_size': args.batch_size,
            'test_batch_size': args.test_batch_size,
            'log_interval': args.log_interval,
            'defense_technique': args.defense_method,
            'attack_method': args.attack_method,
            'eps': args.eps,
            'norm_bound': args.norm_bound,
            'poison_type': args.poison_type,
            'device': device,
            'model_replacement': args.model_replacement,
            'project_frequency': args.project_frequency,
            'adv_lr': args.adv_lr,
            'prox_attack': args.prox_attack,
            'attack_case': args.attack_case,
            'proj': args.proj,
            'stddev': args.stddev,
            'attacker_percent': args.attacker_percent,
            'instance': log_file_name,
            'log_folder': args.log_folder,
            'use_trustworthy': args.use_trustworthy,
            'pdr': args.pdr,
            'degree_nonIID': args.degree_nonIID,

            'kappa1': args.kappa1,
            'kappa2': args.kappa2,
            'kappa3': args.kappa3,
            'kappa4': args.kappa4,
            'optimizer': args.optimizer,
            'epochs_pretrain': args.epochs_pretrain,
            'epochs_cluster': args.epochs_cluster,
            'lr_pretrain': args.lr_pretrain,
            'lr_cluster': args.lr_cluster,
            'beta1': args.beta1,
            'beta2': args.beta2,
            'alpha1': args.alpha1,
            'alpha2': args.alpha2,
            'activation': args.activation,

            # sentiment-140 dataset
            'fraction_of_train': args.fraction_of_train,

            # F3BA attack
            'poisoning_proportion': args.pdr,
            'input_shape': input_shape,
            'backdoor_label': backdoor_label,
            'mgda_normalize': mgda_normalize,
            'kernel_selection': kernel_selection,

            # Adaptive Attack
            'vary_pdr': args.vary_pdr,
            'pdr_low': args.pdr_low,
            'pdr_high': args.pdr_high,
            'model_obfuscation': args.model_obfuscation,
            'noise_level': args.noise_level,
            'simulate_real': args.simulate_real,
            'client_drop_rate': args.client_drop_rate,
            'randomness_attack': args.randomness_attack,
            'attack_prob': args.attack_prob,

            'start_round': args.start_round,
        }

        frequency_fl_trainer = FrequencyFederatedLearningTrainer(arguments=arguments)
        wandb_logging = frequency_fl_trainer.run(wandb_ins)
        # wandb_logging = frequency_fl_trainer.run()

    elif args.fl_mode == 'fixed-pool':
        arguments = {
            'root_dir': root_dir,
            'vanilla_model': vanilla_model,
            'net_avg': net_avg,
            'net_dataidx_map': net_dataidx_map,
            'num_nets': args.num_nets,
            'dataset': args.dataset,
            'model_name': args.model,
            'part_nets_per_round': args.part_nets_per_round,
            'fl_round': args.fl_round,
            'local_training_period': args.local_train_period,
            'adversarial_local_training_period': args.adversarial_local_training_period,
            'lr': args.lr,
            'gamma': args.gamma,
            'num_dps_poisoned_dataset': num_dps_poisoned_dataset,
            'poisoned_train_loader': poisoned_train_loader,
            'clean_train_loader': clean_train_loader,
            'vanilla_test_loader': vanilla_test_loader,
            'targeted_test_loader': targeted_test_loader,
            'batch_size': args.batch_size,
            'test_batch_size': args.test_batch_size,
            'log_interval': args.log_interval,
            'defense_technique': args.defense_method,
            'attack_method': args.attack_method,
            'eps': args.eps,
            'norm_bound': args.norm_bound,
            'poison_type': args.poison_type,
            'device': device,
            'model_replacement': args.model_replacement,
            'project_frequency': args.project_frequency,
            'adv_lr': args.adv_lr,
            'prox_attack': args.prox_attack,
            'attack_case': args.attack_case,
            'proj': args.proj,
            'stddev': args.stddev,
            'pdr': args.pdr,
            'degree_nonIID': args.degree_nonIID,

            'attacker_percent': args.attacker_percent,
            'instance': log_file_name,
            'log_folder': args.log_folder,
            'use_trustworthy': args.use_trustworthy,

            'kappa1': args.kappa1,
            'kappa2': args.kappa2,
            'kappa3': args.kappa3,
            'kappa4': args.kappa4,
            'optimizer': args.optimizer,
            'epochs_pretrain': args.epochs_pretrain,
            'epochs_cluster': args.epochs_cluster,
            'lr_pretrain': args.lr_pretrain,
            'lr_cluster': args.lr_cluster,
            'beta1': args.beta1,
            'beta2': args.beta2,
            'alpha1': args.alpha1,
            'alpha2': args.alpha2,
            'activation': args.activation,

            # sentiment-140 dataset
            'fraction_of_train': args.fraction_of_train,

            # F3BA attack
            'poisoning_proportion': args.pdr,
            'input_shape': input_shape,
            'backdoor_label': backdoor_label,
            'mgda_normalize': mgda_normalize,
            'kernel_selection': kernel_selection,

            # Adaptive Attack
            'vary_pdr': args.vary_pdr,
            'pdr_low': args.pdr_low,
            'pdr_high': args.pdr_high,
            'model_obfuscation': args.model_obfuscation,
            'noise_level': args.noise_level,
            'simulate_real': args.simulate_real,
            'client_drop_rate': args.client_drop_rate,
            'randomness_attack': args.randomness_attack,
            'attack_prob': args.attack_prob,

            'start_round': args.start_round,
        }

        fixed_pool_fl_trainer = FixedPoolFederatedLearningTrainer(arguments=arguments)
        wandb_logging = fixed_pool_fl_trainer.run(wandb_ins)
        # wandb_logging = fixed_pool_fl_trainer.run()
