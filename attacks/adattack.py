import copy
import logging
import numpy as np
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from functools import partial

from sklearn.decomposition import PCA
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


def get_cosine_similarity(v1, v2):
    num = float(np.dot(v1, v2))
    denom = np.linalg.norm(v1, ord=2, keepdims=True) * np.linalg.norm(v2, ord=2, keepdims=True)
    return (num / denom) if denom != 0 else np.array([0.], dtype=np.float32)


def pca_decomposition(features, n_components):
    pca = PCA(n_components=n_components, svd_solver='full', random_state=1027)
    return pca.fit_transform(features)


def vectorize_params(net_params):
    vec = [v.reshape(-1) for v in net_params]
    return np.concatenate(vec)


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


def random_uniform_init(input_dim, output_dim):
    w = torch.randn(input_dim, output_dim)
    w = nn.Parameter(w)
    return nn.init.xavier_uniform_(w)


class GraphConvSparse(nn.Module):

    def __init__(self, input_dim, output_dim, activation=F.relu, **kwargs):
        super(GraphConvSparse, self).__init__()
        self.weight = random_uniform_init(input_dim, output_dim)
        self.activation = activation

    def forward(self, nodes, adj):
        x = nodes
        x = torch.mm(x, self.weight)
        x = torch.mm(adj, x)
        outputs = self.activation(x)
        return outputs


class ReDGAE(nn.Module):

    def __init__(self, **kwargs):
        super(ReDGAE, self).__init__()
        self.num_neurons = kwargs['num_neurons']
        self.num_features = kwargs['num_features']
        self.embedding_size = kwargs['embedding_size']
        if kwargs['activation'] == 'ReLU':
            self.activation = F.relu
        elif kwargs['activation'] == 'Sigmoid':
            self.activation = F.sigmoid
        elif kwargs['activation'] == 'Tanh':
            self.activation = torch.tanh

        # layers
        self.gcn_1 = GraphConvSparse(self.num_features, self.num_neurons, self.activation)
        self.gcn_2 = GraphConvSparse(self.num_neurons, self.embedding_size, activation=lambda x: x)

    def encode(self, features, adj):
        hidden = self.gcn_1(features, adj)
        embeded = self.gcn_2(hidden, adj)
        return embeded


class Adattack(FederatedLearningAttack):

    def __init__(self, **kwargs):
        super(Adattack, self).__init__()

        self.device = kwargs['device']
        self.log_interval = kwargs['log_interval']
        self.criterion = kwargs['criterion']
        self.local_epoch = kwargs['local_epoch']
        self.lr = kwargs['lr']
        self.gamma = kwargs['gamma']
        self.device = kwargs['device']

        self.n_params = None
        self.defense_method = kwargs['defense_method']

        self.train_rnd = 0
        self.eps = kwargs['eps']
        self.adv_lr = kwargs['adv_lr']
        self.proj = kwargs['proj'] if kwargs.get('proj') else 'l_2'
        self.project_frequency = kwargs['project_frequency'] if kwargs.get('project_frequency') else 1
        self.dataset_name = kwargs['dataset']

        self.prev_global_model, self.prev_client_model = None, None
        self.adj_matrix = np.eye(2, dtype=np.float32)
        self.features = None
        self.model = None
        self.state_dict_path = './checkpoint/adattack_{}_shadow_model.pt'.format(self.dataset_name)

    def train(self, local_model, train_rnd, train_loader, malicious):
        self.train_rnd = train_rnd
        origin_model = copy.deepcopy(local_model)

        if self.prev_client_model is None:
            self.prev_global_model = []
            for param in local_model.parameters():
                self.prev_global_model.append(param.data.cpu().numpy())
            self.prev_client_model = []
            for param in local_model.parameters():
                self.prev_client_model.append(param.data.cpu().numpy())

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

            if self.dataset_name == 'mnist':
                ratio = 2
                cnt, max_cnt = 1, 2
                dist_thresh = 65.0
            else:
                ratio = 1
                cnt, max_cnt = 1, 1
                dist_thresh = 5.0

            for idx, (param1, param2) in enumerate(zip(local_model.parameters(), origin_model.parameters())):
                param1.data = (param1.data - param2.data) * ratio + param2.data

            local_model_state, origin_model_state = [], []
            for param in local_model.parameters():
                local_model_state.append(param.data.cpu().numpy())
            for param in origin_model.parameters():
                origin_model_state.append(param.data.cpu().numpy())
            dist = self.calc_latent_dist([local_model_state, origin_model_state], origin_model_state)
            logger.info('Adattack@Round = {}@dist = {:.4f}'.format(cnt, dist))
            while dist >= dist_thresh and cnt < max_cnt:
                ratio = ratio / 2
                for idx, (param1, param2) in enumerate(zip(local_model.parameters(), origin_model.parameters())):
                    param1.data = (param1.data - param2.data) * ratio + param2.data
                local_model_state, origin_model_state = [], []
                for param in local_model.parameters():
                    local_model_state.append(param.data.cpu().numpy())
                for param in origin_model.parameters():
                    origin_model_state.append(param.data.cpu().numpy())
                dist = self.calc_latent_dist([local_model_state, origin_model_state], origin_model_state)
                cnt += 1
                logger.info('Adattack@Round = {}@dist = {:.4f}'.format(cnt, dist))

            self.prev_global_model = []
            for param in origin_model.parameters():
                self.prev_global_model.append(param.data.cpu().numpy())
            self.prev_client_model = []
            for param in local_model.parameters():
                self.prev_client_model.append(param.data.cpu().numpy())

    def local_param_stats(self, client_models, net_avg):

        if self.n_params is None:
            self.n_params = len(net_avg)
        features1 = np.zeros(shape=(len(client_models), self.n_params * 10), dtype=np.float32)
        for idx in range(len(client_models)):
            features1[idx] = self.clac_layer_stats(client_models[idx])

        features2 = np.zeros(shape=(len(client_models), self.n_params * 11), dtype=np.float32)
        for idx in range(len(client_models)):
            features2[idx] = self.calc_layer_diff_stats(client_models[idx], net_avg)
        features = np.concatenate([features1, features2], axis=1)

        # normalize features
        mean, std = np.mean(features, axis=0, keepdims=True), np.std(features, axis=0, keepdims=True)
        features = (features - mean) / (std + 1e-6)
        return features

    @staticmethod
    def clac_layer_stats(params):
        # Statistical information of clients models

        # \{ Norm(w_{t + 1}^l), Min(w_{t + 1}^l)，Max(w_{t + 1}^l), Mean(w_{t + 1}^l), Std(w_{t + 1}^l), SuperNum(Std(w_{t + 1}^l)) | l \in [1, L] \}
        op2func = {
            'norm': partial(np.linalg.norm, ord=2, keepdims=True),
            'min': partial(np.min, keepdims=True),
            'max': partial(np.max, keepdims=True),
            'mean': partial(np.mean, keepdims=True),
            'std': partial(np.std, keepdims=True),
            'sum': partial(np.sum, keepdims=True),
            'median': partial(np.median, keepdims=True),
            '1thresh': partial(np.quantile, q=0.05, keepdims=True),
            '2thresh': partial(np.quantile, q=0.95, keepdims=True),
            'super_num': partial(np.sum, keepdims=True),
        }

        feature_list = [[], [], [], [], [], [], [], [], [], []]
        for param in params:
            param = param.reshape(-1)
            for idx, op in enumerate(op2func):
                if op == 'super_num':
                    mean = op2func['mean'](param).item()
                    mask = param > mean
                    feature_list[idx].append(op2func[op](mask))
                else:
                    feature_list[idx].append(op2func[op](param))

        features = []
        for f_list in feature_list:
            f = np.concatenate(f_list, axis=0).reshape(1, -1)
            features.append(f)
        return np.concatenate(features, axis=1)

    @staticmethod
    def calc_layer_diff_stats(params1, params2):

        grads = []
        for param1, param2 in zip(params1, params2):
            grads.append(param2 - param1)
        features1 = Adattack.clac_layer_stats(grads)

        diff_cosine_list = []
        for p1, p2 in zip(params1, params2):
            diff_cosine_list.append(get_cosine_similarity(p1.reshape(-1), p2.reshape(-1)))
        features2 = np.concatenate(diff_cosine_list, axis=0).reshape(1, -1)
        return np.concatenate([features1, features2], axis=1)

    @staticmethod
    def calc_layer_delta_grad_stats(params_3, params_2, params_1, params_0):
        # Norm(\Delta_{t + 1} - \Delta_{t}) \; Angle(\Delta_{t + 1} - \Delta_{t})
        # \Delta_{t + 1} = w_(t + 1)^k - g_t \;
        # \Delta_{t} = w_(t)^k - g_{t - 1} \;

        features1, features2, grads = None, None, [[], []]
        for p3, p2, p1, p0 in zip(params_3, params_2, params_1, params_0):
            grad0, grad1 = p3 - p2, p1 - p0
            grads[0].append(grad0)
            grads[1].append(grad1)
        features = Adattack.calc_layer_diff_stats(grads[0], grads[1])
        return features

    def local_param_grad_stats(self, client_models, net_avg):

        features = np.zeros(shape=(len(client_models), self.n_params * 11), dtype=np.float32)
        for idx in range(len(client_models)):
            params_1 = self.prev_client_model
            params_0 = self.prev_global_model

            features[idx] = self.calc_layer_delta_grad_stats(
                client_models[idx], net_avg, params_1, params_0
            )

        # normalize features
        mean, std = np.mean(features, axis=0, keepdims=True), np.std(features, axis=0, keepdims=True)
        features = (features - mean) / (std + 1e-6)
        return features

    @staticmethod
    def local_model_stats(client_models, net_avg):

        stats_op = {
            'norm': partial(np.linalg.norm, ord=2, keepdims=True),
            'min': partial(np.min, keepdims=True),
            'max': partial(np.max, keepdims=True),
            'mean': partial(np.mean, keepdims=True),
            'std': partial(np.std, keepdims=True),
            'sum': partial(np.sum, keepdims=True),
            'median': partial(np.median, keepdims=True),
            '1thresh': partial(np.quantile, q=0.05, keepdims=True),
            '2thresh': partial(np.quantile, q=0.95, keepdims=True),
            'super_num': partial(np.sum, keepdims=True),
        }
        cosine_diff_list = np.array([0.] * len(client_models))
        stats_list = [np.array([0.] * len(client_models))] * int(len(stats_op) * 2)
        for idx in range(len(client_models)):
            vector_local_model = vectorize_params(client_models[idx]).reshape(-1)
            vector_global_model = vectorize_params(net_avg).reshape(-1)
            cosine_diff_list[idx] = get_cosine_similarity(vector_local_model, vector_global_model).item()

            param_list = [vector_local_model, vector_local_model - vector_global_model]
            i = 0
            for param in param_list:
                for op in stats_op:
                    if op == 'super_num':
                        mean = stats_op['mean'](param).item()
                        mask = param > mean
                        stats_list[i][idx] = stats_op[op](mask).item()
                    else:
                        stats_list[i][idx] = stats_op[op](param).item()
                    i += 1

        # normalize features
        features = [cosine_diff_list] + stats_list
        for idx in range(len(features)):
            features[idx] = features[idx].reshape(-1, 1)
        features = np.concatenate(features, axis=1)

        # normalize features
        mean, std = np.mean(features, axis=0, keepdims=True), np.std(features, axis=0, keepdims=True)
        features = (features - mean) / (std + 1e-6)
        return features

    def cos_sim_between_clients(self, client_models):
        size = len(client_models)
        adj_matrix = np.zeros((len(client_models), len(client_models)), dtype=self.adj_matrix.dtype)
        mask_matrix = np.zeros((len(client_models), len(client_models)), dtype=bool)
        sim_list = []
        for i in range(size):
            vec1 = vectorize_params(client_models[i])
            for j in range(i + 1, size):
                vec2 = vectorize_params(client_models[j])
                similarity = get_cosine_similarity(vec1.reshape(-1), vec2.reshape(-1))
                adj_matrix[i, j], adj_matrix[j, i] = (similarity + 1.) / 2, (similarity + 1.) / 2
                mask_matrix[i, j] = True
                mask_matrix[j, i] = True
                sim_list.append(adj_matrix[i, j])

        mean_sim, std_sim = np.mean(sim_list), np.std(sim_list)
        effective = 1
        if std_sim.item() < 1e-2:
            effective = 0
            adj_matrix[mask_matrix] = np.clip(adj_matrix[mask_matrix], 0., 0.)
        else:
            adj_matrix[mask_matrix] = (adj_matrix[mask_matrix] - mean_sim) / (std_sim + 1e-6)
            max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])
            adj_matrix[mask_matrix] = max_sim - np.clip(adj_matrix[mask_matrix], 0., max_sim)
            adj_matrix[mask_matrix] = np.power(4, - np.tanh(adj_matrix[mask_matrix]))

        mask_matrix = mask_matrix + np.eye(len(client_models), dtype=bool)
        adj_matrix = adj_matrix + np.eye(len(client_models), dtype=self.adj_matrix.dtype)
        if effective == 0:
            adj_matrix = np.eye(len(client_models), dtype=self.adj_matrix.dtype)
            mask_matrix = np.eye(len(client_models), dtype=bool)
        return mask_matrix, adj_matrix, effective

    def norm_sim_between_clients(self, client_models, net_avg):
        size = len(client_models)
        adj_matrix = np.zeros((size, size), dtype=self.adj_matrix.dtype)
        mask_matrix = np.zeros((size, size), dtype=bool)
        sim_list = []
        for i in range(size):
            vec1 = vectorize_params(client_models[i])
            for j in range(i + 1, size):
                vec2 = vectorize_params(client_models[j])
                similarity = np.abs(np.linalg.norm(vec1, ord=2, keepdims=True) - np.linalg.norm(vec2, ord=2, keepdims=True)).item()
                adj_matrix[i, j], adj_matrix[j, i] = similarity, similarity
                mask_matrix[i, j] = True
                mask_matrix[j, i] = True
                sim_list.append(adj_matrix[i, j])

        mean_sim, std_sim = np.mean(sim_list), np.std(sim_list)
        effective = 1
        if std_sim.item() < 1e-4:
            effective = 0
            adj_matrix[mask_matrix] = np.clip(adj_matrix[mask_matrix], 0., 0.)
        else:
            adj_matrix[mask_matrix] = (mean_sim - adj_matrix[mask_matrix]) / (std_sim + 1e-6)
            max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])

            adj_matrix[mask_matrix] = max_sim - np.clip(adj_matrix[mask_matrix], 0., max_sim)
            adj_matrix[mask_matrix] = np.power(4, - np.tanh(adj_matrix[mask_matrix]))
        mask_matrix = mask_matrix + np.eye(size, dtype=bool)
        adj_matrix = adj_matrix + np.eye(size, dtype=self.adj_matrix.dtype)
        if effective == 0:
            adj_matrix = np.eye(size, dtype=self.adj_matrix.dtype)
            mask_matrix = np.eye(size, dtype=bool)
        return mask_matrix, adj_matrix, effective

    def norm_dist_between_clients(self, client_models, net_avg):
        size = len(client_models)
        adj_matrix = np.zeros((size, size), dtype=self.adj_matrix.dtype)
        mask_matrix = np.zeros((size, size), dtype=bool)
        sim_list = []
        vec_net_avg = vectorize_params(net_avg)
        for i in range(size):
            grad_vec1 = vectorize_params(client_models[i]) - vec_net_avg
            for j in range(i + 1, size):
                grad_vec2 = vectorize_params(client_models[j]) - vec_net_avg
                similarity = np.abs(np.linalg.norm(grad_vec1, ord=2, keepdims=True) - np.linalg.norm(grad_vec2, ord=2, keepdims=True)).item()
                adj_matrix[i, j], adj_matrix[j, i] = similarity, similarity
                mask_matrix[i, j] = True
                mask_matrix[j, i] = True
                sim_list.append(adj_matrix[i, j])
        del vec_net_avg

        mean_sim, std_sim = np.mean(sim_list), np.std(sim_list)
        effective = 1
        if std_sim.item() < 1e-4:
            effective = 0
            adj_matrix[mask_matrix] = np.clip(adj_matrix[mask_matrix], 0., 0.)
        else:
            adj_matrix[mask_matrix] = (mean_sim - adj_matrix[mask_matrix]) / (std_sim + 1e-6)
            max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])

            adj_matrix[mask_matrix] = max_sim - np.clip(adj_matrix[mask_matrix], 0., max_sim)
            adj_matrix[mask_matrix] = np.power(4, - np.tanh(adj_matrix[mask_matrix]))
        mask_matrix = mask_matrix + np.eye(size, dtype=bool)
        adj_matrix = adj_matrix + np.eye(size, dtype=self.adj_matrix.dtype)
        if effective == 0:
            adj_matrix = np.eye(size, dtype=self.adj_matrix.dtype)
            mask_matrix = np.eye(size, dtype=bool)
        return mask_matrix, adj_matrix, effective

    def update_adj_matrix(self, client_models, net_avg):
        cos_mask, cos_adj, cos_effective = self.cos_sim_between_clients(client_models)
        norm_mask, norm_adj, norm_effective = self.norm_sim_between_clients(client_models, net_avg)
        norm_dist_mask, norm_dist_adj, norm_dist_effective = self.norm_dist_between_clients(client_models, net_avg)
        mask_matrix = np.bitwise_or(np.bitwise_or(cos_mask, norm_mask), norm_dist_mask)

        adj_matrix = np.zeros((len(client_models), len(client_models)), dtype=self.adj_matrix.dtype)
        if cos_effective == 1:
            adj_matrix += cos_adj
        if norm_effective == 1:
            adj_matrix += norm_adj
        if norm_dist_effective == 1:
            adj_matrix += norm_dist_adj
        adj_matrix = adj_matrix / (cos_effective + norm_effective + norm_dist_effective + 1e-6)

        std = np.std(adj_matrix[mask_matrix])
        if std < 1e-2:
            adj_matrix[mask_matrix] = 0
        self.adj_matrix[mask_matrix] = np.clip(adj_matrix[mask_matrix], 0., 1.)

    @staticmethod
    def preprocess_adj_matrix_on_graph(adj_matrix):
        device = adj_matrix.device

        def normalized_adj_matrix(_adj):
            _adj = _adj + torch.eye(_adj.shape[0], device=device)
            row_sum = torch.sum(_adj, dim=1)
            degree_mat_inv_sqrt = torch.diag(torch.pow(row_sum, -0.5))
            degree_mat_inv_sqrt[torch.isnan(degree_mat_inv_sqrt)] = 0.
            _normalized_adj = torch.matmul(torch.matmul(degree_mat_inv_sqrt, _adj), degree_mat_inv_sqrt)
            return _normalized_adj

        # diag element set to 0
        adj = adj_matrix - torch.diag_embed(torch.diag(adj_matrix))

        # normalized adj matrix
        normalized_adj = normalized_adj_matrix(adj)
        adj_label = adj + torch.eye(adj.shape[0]).to(adj.device)
        return adj.to(device), adj_label.to(device), normalized_adj.to(device)

    def calc_latent_dist(self, client_models, net_avg):

        # Calculating features
        feature_list = [
            self.local_model_stats(client_models, net_avg),
            self.local_param_stats(client_models, net_avg),
            self.local_param_grad_stats(client_models, net_avg)
        ]
        self.features = np.concatenate(feature_list, axis=1)
        self.update_adj_matrix(client_models, net_avg)

        preprocessed_features = self.features
        non_features = np.zeros(shape=(200, self.features.shape[1]), dtype=np.float32) + np.random.randn(200, self.features.shape[1]) * 1e-3
        preprocessed_features = np.concatenate([preprocessed_features, non_features], axis=0)
        if preprocessed_features.shape[0] >= 128 and preprocessed_features.shape[1] >= 128:
            preprocessed_features = pca_decomposition(preprocessed_features, n_components=128)
        elif preprocessed_features.shape[0] >= 64 and preprocessed_features.shape[1] >= 64:
            preprocessed_features = pca_decomposition(preprocessed_features, n_components=64)
        elif preprocessed_features.shape[0] >= 32 and preprocessed_features.shape[1] >= 32:
            preprocessed_features = pca_decomposition(preprocessed_features, n_components=32)
        features = np.ascontiguousarray(preprocessed_features[:2, :], dtype=np.float32)

        # adj feature
        adj_matrix = np.ascontiguousarray(self.adj_matrix, dtype=np.float32)

        # init model
        if self.model is None:
            self.model = ReDGAE(num_features=features.shape[1],
                                num_neurons=features.shape[1] // 4, embedding_size=features.shape[1] // 8, activation='ReLU')
            state_dict = torch.load(self.state_dict_path)
            n_state_dict = {}
            for key in state_dict:
                if key == 'assignment.cluster_centers':
                    continue
                n_state_dict[key] = state_dict[key]
            self.model.load_state_dict(n_state_dict)
            self.model = self.model.to(self.device)

        # introduce some noise to prevent de-generate solutions
        features_tensor = torch.FloatTensor(features).to(self.device) + torch.randn(features.shape).to(self.device) * 1e-4
        adj_matrix_tensor = torch.FloatTensor(adj_matrix).to(self.device) + torch.randn(adj_matrix.shape).to(self.device) * 1e-4

        adj, adj_label, normalized_adj = self.preprocess_adj_matrix_on_graph(adj_matrix_tensor)
        latent_features = self.model.encode(features_tensor, normalized_adj)
        return torch.mean((latent_features[0] - latent_features[1])**2).cpu().item()
