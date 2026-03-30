import collections
import logging
import pickle
import random
import copy
from functools import partial

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import hdbscan
from sklearn.decomposition import PCA

from defense.base import Defense

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


def pca_decomposition(features, n_components):
    pca = PCA(n_components=n_components, svd_solver='full', random_state=1027)
    return pca.fit_transform(features)


def get_cosine_similarity(v1, v2):
    num = float(np.dot(v1, v2))
    denom = np.linalg.norm(v1, ord=2, keepdims=True) * np.linalg.norm(v2, ord=2, keepdims=True)
    return (num / denom) if denom != 0 else np.array([0.], dtype=np.float32)


def vectorize_params(net_params):
    vec = [v.reshape(-1) for v in net_params]
    return np.concatenate(vec)


def random_uniform_init(input_dim, output_dim):
    w = torch.randn(input_dim, output_dim)
    w = nn.Parameter(w)
    return nn.init.xavier_uniform_(w)


def target_distribution(q):
    p = torch.nn.functional.one_hot(torch.argmax(q, dim=1), q.shape[1]).to(dtype=torch.float32)
    return p


def q_mat(X, clu_centers, alpha=1.0):
    if X.size == 0:
        q = np.array([])
    else:
        q = 1.0 / (1.0 + (np.sum(np.square(np.expand_dims(X, 1) - clu_centers), axis=2) / alpha))
        q = q ** ((alpha + 1.0) / 2.0)
        q = np.transpose(np.transpose(q) / np.sum(q, axis=1))
    return q


def np_softmax(arr):
    exp_arr = np.exp(arr)
    return exp_arr / np.sum(exp_arr)


def generate_unconflicted_data_index(emb, centers_emb, beta1, beta2):
    unconf_indices = []
    conf_indices = []
    q = q_mat(emb, centers_emb, alpha=1.0)
    confidence1 = np.zeros((q.shape[0],))
    confidence2 = np.zeros((q.shape[0],))
    a = np.argsort(q, axis=1)
    for i in range(q.shape[0]):
        confidence1[i] = q[i, a[i, -1]]

        # `case`: only one cluster center
        if q.shape[1] == 1:
            if confidence1[i] > beta1:
                unconf_indices.append(i)
            else:
                conf_indices.append(i)
            continue

        confidence2[i] = q[i, a[i, -2]]
        if confidence1[i] > beta1 and (confidence1[i] - confidence2[i]) > beta2:
            unconf_indices.append(i)
        else:
            conf_indices.append(i)
    unconf_indices = np.asarray(unconf_indices, dtype=int)
    conf_indices = np.asarray(conf_indices, dtype=int)
    return unconf_indices, conf_indices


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


class ClusterAssignment(nn.Module):

    def __init__(self, cluster_number, embedding_dimension, alpha, cluster_centers=None):
        super(ClusterAssignment, self).__init__()

        self.embedding_dimension = embedding_dimension
        self.cluster_number = cluster_number
        self.alpha = alpha

        if cluster_centers is None:
            init_cluster_centers = torch.zeros(self.cluster_number, self.embedding_dimension, dtype=torch.float32)
            nn.init.xavier_normal_(init_cluster_centers)
        else:
            init_cluster_centers = cluster_centers

        self.cluster_centers = nn.Parameter(init_cluster_centers)

    def forward(self, inputs):
        norm_squared = torch.sum((inputs.unsqueeze(dim=1) - self.cluster_centers) ** 2, 2)
        numerator = 1. / (1. + (norm_squared / self.alpha))
        power = float(self.alpha + 1.) / 2.
        numerator = numerator ** power
        return numerator / torch.sum(numerator, dim=1, keepdim=True)

    @torch.no_grad()
    def calc_dist(self, inputs):
        q = self.forward(inputs)
        y_pred = np.argmax(q.detach().cpu().numpy(), axis=1)

        cluster_centers = self.cluster_centers[y_pred.reshape(1, -1)]
        delta = inputs - cluster_centers
        y_dist = torch.sqrt(
            torch.einsum('acb, abc -> ac', delta.unsqueeze(dim=1), delta.unsqueeze(dim=2))
        ).squeeze(dim=1).detach().cpu().numpy()

        prob = q.detach().cpu().numpy()
        y_prob = np.max(prob, axis=1, keepdims=False)
        return y_pred, y_dist, y_prob


class ReDGAE(nn.Module):

    def __init__(self, **kwargs):
        super(ReDGAE, self).__init__()
        self.num_neurons = kwargs['num_neurons']
        self.num_features = kwargs['num_features']
        self.embedding_size = kwargs['embedding_size']
        self.n_clusters = 0
        self.alpha1 = kwargs['alpha1']
        self.alpha2 = kwargs['alpha2']
        if kwargs['activation'] == 'ReLU':
            self.activation = F.relu
        elif kwargs['activation'] == 'Sigmoid':
            self.activation = F.sigmoid
        elif kwargs['activation'] == 'Tanh':
            self.activation = torch.tanh

        # layers
        self.gcn_1 = GraphConvSparse(self.num_features, self.num_neurons, self.activation)
        self.gcn_2 = GraphConvSparse(self.num_neurons, self.embedding_size, activation=lambda x: x)
        self.assignment = None
        self.kl_loss = nn.KLDivLoss(reduction='sum')

    def re_init_assignment(self, n_clusters, device):
        self.n_clusters = n_clusters
        if self.assignment is not None:
            del self.assignment
        self.assignment = ClusterAssignment(self.n_clusters, self.embedding_size, self.alpha1).to(device)

    def encode(self, features, adj):
        hidden = self.gcn_1(features, adj)
        embeded = self.gcn_2(hidden, adj)
        return embeded

    @staticmethod
    def decode(z):
        x = torch.matmul(z, z.t())
        A_pred = torch.sigmoid(torch.matmul(z, z.t()))
        return A_pred

    def pretrain(self, adj, features, adj_label, optimizer, epochs, lr):
        if optimizer == 'Adam':
            opti = optim.Adam(self.parameters(), lr=lr, weight_decay=0.001)
        elif optimizer == 'SGD':
            opti = optim.SGD(self.parameters(), lr=lr, momentum=0.9)
        elif optimizer == 'RMSProp':
            opti = optim.RMSprop(self.parameters(), lr=lr)
        else:
            raise NotImplementedError('Optimizer [{}] Is Not Implemented'.format(optimizer))

        z = None
        km = KMeans(n_clusters=self.n_clusters, n_init=1314)
        best_loss, embeded_vectors = 1e3, None
        for idx in range(epochs):
            opti.zero_grad()
            z = self.encode(features, adj)
            x_ = self.decode(z)
            target = torch.clamp(adj_label, 1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(x_.reshape(-1), target.reshape(-1))
            loss.backward()
            opti.step()
            if idx == 0 or idx % 50 == 0:
                logger.info('[GuardFL] GCN Reconstruction Loss = {:.4f}'.format(loss.detach().cpu().numpy()))
                if loss.detach().cpu().numpy() < best_loss:
                    best_loss = loss.detach().cpu().numpy()
                    embeded_vectors = z.detach().clone()
        km.fit(embeded_vectors.cpu().numpy())
        clu_centers = torch.tensor(km.cluster_centers_, dtype=torch.float32, requires_grad=True)
        self.assignment.state_dict()['cluster_centers'].copy_(clu_centers)

    def loss(self, q, p, x_, adj_label):
        target = torch.clamp(adj_label, 1e-6, 1.0 - 1e-6)
        loss_recons = F.binary_cross_entropy(x_.reshape(-1), target.reshape(-1))
        loss_clus = self.kl_loss(torch.log(q), p)
        # removing clu_loss
        # loss = loss_recons
        loss = loss_recons + self.alpha2 * loss_clus
        return loss, loss_recons, loss_clus

    def run_exec(self, normalized_adj, features, adj, adj_label, optimizer, epochs, lr, beta1, beta2):

        km = KMeans(n_clusters=self.n_clusters, n_init=20)
        z = self.encode(features, normalized_adj)
        km.fit(z.detach().cpu().numpy())
        clu_centers = torch.tensor(km.cluster_centers_, dtype=torch.float32, requires_grad=True)
        self.assignment.state_dict()['cluster_centers'].copy_(clu_centers)

        if optimizer == 'Adam':
            opti = optim.Adam(self.parameters(), lr=lr, weight_decay=0.001)
        elif optimizer == 'SGD':
            opti = optim.SGD(self.parameters(), lr=lr, momentum=0.9)
        elif optimizer == 'RMSProp':
            opti = optim.RMSprop(self.parameters(), lr=lr)
        else:
            raise NotImplementedError('Optimizer [{}] Is Not Implemented'.format(optimizer))

        epoch_stable, previous_unconflicted, previous_conflicted = 0, [], []
        p, unconflicted_ind, conflicted_ind = [], None, None
        best_loss, embeded_vectors = 1e3, None
        for epoch in range(epochs):
            opti.zero_grad()
            emb = self.encode(features, normalized_adj)
            q = self.assignment(emb)
            if epoch % 15 == 0:
                p = target_distribution(q.detach())
            x_ = self.decode(emb)
            if epoch % 15 == 0:
                unconflicted_ind, conflicted_ind = generate_unconflicted_data_index(emb.detach().cpu().numpy(),
                                                                                    self.assignment.cluster_centers.detach().cpu().numpy(), beta1,
                                                                                    beta2)
                if epoch == 0 and unconflicted_ind.shape[0] > 0:
                    adj, adj_label = self.update_graph(adj, emb, unconflicted_ind)

            if len(previous_unconflicted) < len(unconflicted_ind):
                emb_unconf = emb[unconflicted_ind]
                p_unconf = p[unconflicted_ind]
                q_unconf = q[unconflicted_ind]
                previous_conflicted = conflicted_ind
                previous_unconflicted = unconflicted_ind
            else:
                epoch_stable += 1
                emb_unconf = emb[previous_unconflicted]
                p_unconf = p[previous_unconflicted]
                q_unconf = q[previous_unconflicted]
            if epoch_stable >= 15:
                epoch_stable = 0
                beta1 = beta1 * 0.95
                beta2 = beta2 * 0.85
            if epoch % 20 == 0 and epoch <= 120 and unconflicted_ind.shape[0] > 0:
                adj, adj_label = self.update_graph(adj, emb, unconflicted_ind)
            loss, loss_recons, loss_clu = self.loss(q_unconf, p_unconf, x_, adj_label)

            if epoch == 0 or (epoch + 1) % 50 == 0:
                logger.info('[GuardFL] GCN Cluster Loss = {:.4f}@Reconstruction Loss = {:.4f}@Cluster Loss = {:.4f}'.format(
                    loss.detach().cpu().numpy(), loss_recons.detach().cpu().numpy(), loss_clu.detach().cpu().numpy()
                ))

                if loss.detach().cpu().numpy() < best_loss:
                    best_loss = loss.detach().cpu().numpy()
                    embeded_vectors = emb.detach().clone()

            loss.backward()
            opti.step()

        y_pred, y_dist, y_prob = self.assignment.calc_dist(embeded_vectors)
        return y_pred, y_dist, y_prob

    def predict(self, emb):
        with torch.no_grad():
            q = self.assignment(emb)
            out = np.argmax(q.detach().cpu().numpy(), axis=1)
        return out

    def generate_centers(self, emb_unconf, y_pred):
        centers = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(emb_unconf.detach().cpu().numpy())
        _, indices = centers.kneighbors(self.assignment.cluster_centers.detach().cpu().numpy())
        return indices[y_pred]

    def update_graph(self, adj, emb, unconf_indices):
        device = adj.device
        y_pred = self.predict(emb)
        emb_unconf = emb[unconf_indices]
        idx = unconf_indices[self.generate_centers(emb_unconf, y_pred)]

        adj_np = adj.detach().cpu().numpy()
        adj_np = adj_np[adj_np > 0].reshape(-1)
        low_edge_thresh = np.quantile(adj_np, q=0.01).item()
        high_edge_thresh = np.quantile(adj_np, q=0.99).item()
        for i, k in enumerate(unconf_indices):

            adj_k = []
            for j in range(adj[k].shape[0]):
                if adj[k, j] > high_edge_thresh and k != j:
                    adj_k.append(j)

            if not (np.isin(idx[i], adj_k)) and (y_pred[k] == y_pred[idx[i]]) and k != idx[i]:
                adj[k, idx[i]] = random.uniform(high_edge_thresh, 1.0)

            for j in adj_k:
                if np.isin(j, unconf_indices) and (y_pred[k] != y_pred[j]):
                    adj[k, j] = random.uniform(0., low_edge_thresh)

        adj_label = adj + torch.eye(adj.shape[0], dtype=torch.float32).to(device)
        return adj.to(device), adj_label.to(device)


class GuardFL(Defense):

    def __init__(self, n_clients, kappa1, kappa2, kappa3, kappa4, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_clients = n_clients
        self.prev_global = None
        self.prev_client_models = None  # { 'client_id': 'params' }
        self.kappa1 = kappa1
        self.kappa2 = kappa2
        self.kappa3 = kappa3
        self.kappa4 = kappa4
        self.features = None
        self.n_clients = n_clients
        self.adj_matrix = np.eye(n_clients, dtype=np.float32)

        self.optimizer = kwargs['optimizer']
        self.epochs_pretrain = kwargs['epochs_pretrain']
        self.epochs_cluster = kwargs['epochs_cluster']
        self.lr_pretrain = kwargs['lr_pretrain']
        self.lr_cluster = kwargs['lr_cluster']
        self.beta1 = kwargs['beta1']
        self.beta2 = kwargs['beta2']
        self.kwargs = kwargs

        self.model = None
        self.n_params = None

        self.clients_benign_scores = np.random.randn(self.n_clients) * 1e-3
        self.n_clusters = None
        self.median_grad_norm = 0.
        self.median_model_norm = 0.
        self.n_round = 0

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
        features1 = GuardFL.clac_layer_stats(grads)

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
        features = GuardFL.calc_layer_diff_stats(grads[0], grads[1])
        return features

    def local_param_stats(self, client_models, g_user_indices, net_avg):

        features1 = np.zeros(shape=(self.n_clients, self.n_params * 10), dtype=np.float32)
        for idx, gui in enumerate(g_user_indices):
            features1[gui] = self.clac_layer_stats(client_models[idx])

        features2 = np.zeros(shape=(self.n_clients, self.n_params * 11), dtype=np.float32)
        for idx, gui in enumerate(g_user_indices):
            features2[gui] = self.calc_layer_diff_stats(client_models[idx], net_avg)
        features = np.concatenate([features1, features2], axis=1)

        # normalize features
        mean, std = np.mean(features[g_user_indices], axis=0, keepdims=True), np.std(features[g_user_indices], axis=0, keepdims=True)
        features[g_user_indices] = (features[g_user_indices] - mean) / (std + 1e-6)
        return features

    def local_param_grad_stats(self, client_models, g_user_indices, net_avg):

        features = np.zeros(shape=(self.n_clients, self.n_params * 11), dtype=np.float32)
        for idx, gui in enumerate(g_user_indices):
            if gui in self.prev_client_models:
                params_1 = self.prev_client_models[gui]
            else:
                params_1 = net_avg
            params_0 = self.prev_global

            features[gui] = self.calc_layer_delta_grad_stats(
                client_models[idx], net_avg, params_1, params_0
            )

        # normalize features
        mean, std = np.mean(features[g_user_indices], axis=0, keepdims=True), np.std(features[g_user_indices], axis=0, keepdims=True)
        features[g_user_indices] = (features[g_user_indices] - mean) / (std + 1e-6)
        return features

    def local_model_stats(self, client_models, g_user_indices, net_avg):

        # removing layer-wise features
        # stats_op = {
        #     'norm': partial(np.linalg.norm, ord=2, keepdims=True),
        #     'min': partial(np.min, keepdims=True),
        #     'max': partial(np.max, keepdims=True),
        #     'mean': partial(np.mean, keepdims=True),
        #     'std': partial(np.std, keepdims=True),
        #     'sum': partial(np.sum, keepdims=True),
        # }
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
        cosine_diff_list = np.array([0.] * self.n_clients)
        stats_list = [np.array([0.] * self.n_clients)] * int(len(stats_op) * 2)
        for idx, gui in enumerate(g_user_indices):
            vector_local_model = vectorize_params(client_models[idx]).reshape(-1)
            vector_global_model = vectorize_params(net_avg).reshape(-1)
            cosine_diff_list[gui] = get_cosine_similarity(vector_local_model, vector_global_model).item()

            param_list = [vector_local_model, vector_local_model - vector_global_model]
            idx = 0
            for param in param_list:
                for op in stats_op:
                    if op == 'super_num':
                        mean = stats_op['mean'](param).item()
                        mask = param > mean
                        stats_list[idx][gui] = stats_op[op](mask).item()
                    else:
                        stats_list[idx][gui] = stats_op[op](param).item()
                    idx += 1

        logger.info('[GuardFL] g_user_indices = {} @ cosine similarity = {}'.format(
            ', '.join([str(i) for i in g_user_indices]),
            ', '.join(['{:.4f}'.format(v) for v in cosine_diff_list[g_user_indices]]),
        ))

        # normalize features
        features = [cosine_diff_list] + stats_list
        for idx in range(len(features)):
            features[idx] = features[idx].reshape(-1, 1)
        features = np.concatenate(features, axis=1)

        # normalize features
        mean, std = np.mean(features[g_user_indices], axis=0, keepdims=True), np.std(features[g_user_indices], axis=0, keepdims=True)
        features[g_user_indices] = (features[g_user_indices] - mean) / (std + 1e-6)
        return features

    def update_feature_matrix(self, client_models, g_user_indices, net_avg):

        if self.n_params is None:
            self.n_params = len(net_avg)

        # removing layer-wise features
        # feature_list = [
        #     self.local_model_stats(client_models, g_user_indices, net_avg),
        # ]
        feature_list = [
            self.local_model_stats(client_models, g_user_indices, net_avg),
            self.local_param_stats(client_models, g_user_indices, net_avg),
            self.local_param_grad_stats(client_models, g_user_indices, net_avg)
        ]
        features = np.concatenate(feature_list, axis=1)

        if self.features is None:
            self.features = np.random.randn(*features.shape) * 1e-4
        self.features[g_user_indices] = self.kappa1 * self.features[g_user_indices] + (1 - self.kappa1) * features[g_user_indices]

    def param_cos_sim_between_clients(self, client_models, g_user_indices):
        size = len(g_user_indices)
        adj_matrix = np.zeros((self.n_clients, self.n_clients), dtype=self.adj_matrix.dtype)
        mask_matrix = np.zeros((self.n_clients, self.n_clients), dtype=bool)
        sim_list = []
        for i in range(size):
            vec1 = vectorize_params(client_models[i])
            for j in range(i + 1, size):
                vec2 = vectorize_params(client_models[j])
                similarity = get_cosine_similarity(vec1.reshape(-1), vec2.reshape(-1))
                adj_matrix[g_user_indices[i], g_user_indices[j]], adj_matrix[g_user_indices[j], g_user_indices[i]] = \
                    (similarity + 1.) / 2, (similarity + 1.) / 2
                mask_matrix[g_user_indices[i], g_user_indices[j]] = True
                mask_matrix[g_user_indices[j], g_user_indices[i]] = True
                sim_list.append(adj_matrix[g_user_indices[i], g_user_indices[j]])

        mean_sim, std_sim = np.mean(sim_list), np.std(sim_list)
        max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])
        logger.info('[GuardFL] Param Cosine Similarity Between Models Mean = {:.4f}@Std = {:.4f}'.format(mean_sim.item(), std_sim.item()))
        logger.info('[GuardFL] Param Cosine Similarity Between Models Minimal = {:.4f}@Maximal = {:.4f}'.format(min_sim.item(), max_sim.item()))

        adj_matrix[mask_matrix] = adj_matrix[mask_matrix] - mean_sim
        if max_sim < 5:
            adj_matrix[mask_matrix] = np.power(1e6, adj_matrix[mask_matrix])
        elif max_sim > 10:
            adj_matrix[mask_matrix] = np.power(np.e, adj_matrix[mask_matrix])
        else:
            adj_matrix[mask_matrix] = np.power(1e2, adj_matrix[mask_matrix])
        max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])
        adj_matrix[mask_matrix] = (adj_matrix[mask_matrix] - min_sim) / (max_sim - min_sim + 1e-6)

        adj_matrix = adj_matrix + np.eye(self.n_clients, dtype=self.adj_matrix.dtype)
        return mask_matrix, adj_matrix, std_sim.item()

    def grad_cos_sim_between_clients(self, client_models, g_user_indices, net_avg):
        size = len(g_user_indices)
        adj_matrix = np.zeros((self.n_clients, self.n_clients), dtype=self.adj_matrix.dtype)
        mask_matrix = np.zeros((self.n_clients, self.n_clients), dtype=bool)
        sim_list = []
        vec_net_avg = vectorize_params(net_avg)
        for i in range(size):
            vec1 = vectorize_params(client_models[i]) - vec_net_avg
            for j in range(i + 1, size):
                vec2 = vectorize_params(client_models[j]) - vec_net_avg
                similarity = get_cosine_similarity(vec1.reshape(-1), vec2.reshape(-1))
                adj_matrix[g_user_indices[i], g_user_indices[j]], adj_matrix[g_user_indices[j], g_user_indices[i]] = \
                    (similarity + 1.) / 2, (similarity + 1.) / 2
                mask_matrix[g_user_indices[i], g_user_indices[j]] = True
                mask_matrix[g_user_indices[j], g_user_indices[i]] = True
                sim_list.append(adj_matrix[g_user_indices[i], g_user_indices[j]])

        mean_sim, std_sim = np.mean(sim_list), np.std(sim_list)
        max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])
        logger.info('[GuardFL] Grad Cosine Similarity Between Models Mean = {:.4f}@Std = {:.4f}'.format(mean_sim.item(), std_sim.item()))
        logger.info('[GuardFL] Grad Cosine Similarity Between Models Minimal = {:.4f}@Maximal = {:.4f}'.format(min_sim.item(), max_sim.item()))

        adj_matrix[mask_matrix] = adj_matrix[mask_matrix] - mean_sim
        if max_sim < 5:
            adj_matrix[mask_matrix] = np.power(1e6, adj_matrix[mask_matrix])
        elif max_sim > 10:
            adj_matrix[mask_matrix] = np.power(np.e, adj_matrix[mask_matrix])
        else:
            adj_matrix[mask_matrix] = np.power(1e2, adj_matrix[mask_matrix])
        max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])
        adj_matrix[mask_matrix] = (adj_matrix[mask_matrix] - min_sim) / (max_sim - min_sim + 1e-6)

        adj_matrix = adj_matrix + np.eye(self.n_clients, dtype=self.adj_matrix.dtype)
        return mask_matrix, adj_matrix, std_sim.item()

    def param_norm_sim_between_clients(self, client_models, g_user_indices, net_avg):
        size = len(g_user_indices)
        adj_matrix = np.zeros((self.n_clients, self.n_clients), dtype=self.adj_matrix.dtype)
        mask_matrix = np.zeros((self.n_clients, self.n_clients), dtype=bool)
        sim_list = []
        for i in range(size):
            vec1 = vectorize_params(client_models[i])
            for j in range(i + 1, size):
                vec2 = vectorize_params(client_models[j])
                similarity = np.abs(np.linalg.norm(vec1, ord=2, keepdims=True) - np.linalg.norm(vec2, ord=2, keepdims=True)).item()
                adj_matrix[g_user_indices[i], g_user_indices[j]], adj_matrix[g_user_indices[j], g_user_indices[i]] = similarity, similarity
                mask_matrix[g_user_indices[i], g_user_indices[j]] = True
                mask_matrix[g_user_indices[j], g_user_indices[i]] = True
                sim_list.append(adj_matrix[g_user_indices[i], g_user_indices[j]])

        mean_sim, std_sim = np.mean(sim_list), np.std(sim_list)
        max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])
        logger.info('[GuardFL] Param Norm Similarity Between Models Mean = {:.4f}@Std = {:.4f}'.format(mean_sim.item(), std_sim.item()))
        logger.info('[GuardFL] Param Norm Similarity Between Models Minimal = {:.4f}@Maximal = {:.4f}'.format(min_sim.item(), max_sim.item()))

        adj_matrix[mask_matrix] = adj_matrix[mask_matrix] - mean_sim
        if max_sim < 5:
            adj_matrix[mask_matrix] = np.power(1e6, adj_matrix[mask_matrix])
        elif max_sim > 10:
            adj_matrix[mask_matrix] = np.power(np.e, adj_matrix[mask_matrix])
        else:
            adj_matrix[mask_matrix] = np.power(1e2, adj_matrix[mask_matrix])
        max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])
        adj_matrix[mask_matrix] = (max_sim - adj_matrix[mask_matrix]) / (max_sim - min_sim + 1e-6)

        adj_matrix = adj_matrix + np.eye(self.n_clients, dtype=self.adj_matrix.dtype)
        return mask_matrix, adj_matrix, std_sim.item()

    def grad_norm_sim_between_clients(self, client_models, g_user_indices, net_avg):
        size = len(g_user_indices)
        adj_matrix = np.zeros((self.n_clients, self.n_clients), dtype=self.adj_matrix.dtype)
        mask_matrix = np.zeros((self.n_clients, self.n_clients), dtype=bool)
        sim_list = []
        vec_net_avg = vectorize_params(net_avg)
        for i in range(size):
            grad_vec1 = vectorize_params(client_models[i]) - vec_net_avg
            for j in range(i + 1, size):
                grad_vec2 = vectorize_params(client_models[j]) - vec_net_avg
                similarity = np.abs(np.linalg.norm(grad_vec1, ord=2, keepdims=True) - np.linalg.norm(grad_vec2, ord=2, keepdims=True)).item()
                adj_matrix[g_user_indices[i], g_user_indices[j]], adj_matrix[g_user_indices[j], g_user_indices[i]] = similarity, similarity
                mask_matrix[g_user_indices[i], g_user_indices[j]] = True
                mask_matrix[g_user_indices[j], g_user_indices[i]] = True
                sim_list.append(adj_matrix[g_user_indices[i], g_user_indices[j]])
        del vec_net_avg

        mean_sim, std_sim = np.mean(sim_list), np.std(sim_list)
        max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])
        logger.info('[GuardFL] Grad Norm Similarity Between Models Mean = {:.4f}@Std = {:.4f}'.format(mean_sim.item(), std_sim.item()))
        logger.info('[GuardFL] Grad Norm Similarity Between Models Minimal = {:.4f}@Maximal = {:.4f}'.format(min_sim.item(), max_sim.item()))

        adj_matrix[mask_matrix] = adj_matrix[mask_matrix] - mean_sim
        if max_sim < 5:
            adj_matrix[mask_matrix] = np.power(1e6, adj_matrix[mask_matrix])
        elif max_sim > 10:
            adj_matrix[mask_matrix] = np.power(np.e, adj_matrix[mask_matrix])
        else:
            adj_matrix[mask_matrix] = np.power(1e2, adj_matrix[mask_matrix])
        max_sim, min_sim = np.max(adj_matrix[mask_matrix]), np.min(adj_matrix[mask_matrix])
        adj_matrix[mask_matrix] = (max_sim - adj_matrix[mask_matrix]) / (max_sim - min_sim + 1e-6)

        adj_matrix = adj_matrix + np.eye(self.n_clients, dtype=self.adj_matrix.dtype)
        return mask_matrix, adj_matrix, std_sim.item()

    def update_adj_matrix(self, client_models, g_user_indices, net_avg):
        param_cos_mask, param_cos_adj, param_cos_info = self.param_cos_sim_between_clients(client_models, g_user_indices)
        grad_cos_mask, grad_cos_adj, grad_cos_info = self.grad_cos_sim_between_clients(client_models, g_user_indices, net_avg)
        param_norm_mask, param_norm_adj, param_norm_info = self.param_norm_sim_between_clients(client_models, g_user_indices, net_avg)
        grad_norm_mask, grad_norm_adj, grad_norm_info = self.grad_norm_sim_between_clients(client_models, g_user_indices, net_avg)
        mask_matrix = np.bitwise_or(np.bitwise_or(np.bitwise_or(param_cos_mask, grad_cos_mask), param_norm_mask), grad_norm_mask)

        candidate_list = [1, 1, 1, 1]
        candidate_adj_list = [param_cos_adj, grad_cos_adj, param_norm_adj, grad_norm_adj]

        sum_ratio = np.sum(candidate_list)
        adj_matrix = None
        for idx in range(len(candidate_list)):
            if adj_matrix is None:
                adj_matrix = candidate_adj_list[idx] * candidate_list[idx] / sum_ratio
                continue
            adj_matrix += candidate_adj_list[idx] * candidate_list[idx] / sum_ratio

        std = np.std(adj_matrix[mask_matrix])
        if std < 1e-2:
            adj_matrix[mask_matrix] = 0
        self.adj_matrix[mask_matrix] = np.clip(self.kappa2 * self.adj_matrix[mask_matrix] + (1.0 - self.kappa2) * adj_matrix[mask_matrix], 0., 1.)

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

    @staticmethod
    def model2params(model):
        params = []
        for param in model.parameters():
            params.append(param.detach().cpu().numpy())
        return params

    def exec(self, client_models, *args, **kwargs):
        g_user_indices, net_avg, selected_attackers, device = kwargs['g_user_indices'], kwargs['net_avg'], \
            kwargs['selected_attackers'], kwargs['device']

        local_net_avg = copy.deepcopy(self.model2params(net_avg))
        local_client_models = [copy.deepcopy(self.model2params(c)) for c in client_models]
        if self.prev_global is None and self.prev_client_models is None:
            self.prev_global = copy.deepcopy(local_net_avg)
            id2models = {client_id: params for client_id, params in zip(g_user_indices, local_client_models)}
            self.prev_client_models = copy.deepcopy(id2models)

        # JUST for debugging
        client_model_norms = []
        client_model_grad_norms = []
        vec_net_avg = vectorize_params(local_net_avg).reshape(-1)
        for gui, local_model in zip(g_user_indices, local_client_models):
            vec_local_model = vectorize_params(local_model).reshape(-1)
            model_norm = np.linalg.norm(vec_local_model, ord=2, keepdims=True).item()
            grad_norm = np.linalg.norm(vec_local_model - vec_net_avg, ord=2, keepdims=True).item()
            client_model_norms.append(model_norm)
            client_model_grad_norms.append(grad_norm)
            logger.info('[GuardFL] Model Id = {}@Model Norm = {:.4f}@Grad Norm = {:.4f}'.format(gui, model_norm, grad_norm))
        del vec_net_avg

        # build node features and edge matrix
        self.update_feature_matrix(local_client_models, g_user_indices, local_net_avg)
        self.update_adj_matrix(local_client_models, g_user_indices, local_net_avg)

        # save to the next round
        id2models = {client_id: params for client_id, params in zip(g_user_indices, local_client_models)}
        self.prev_client_models = copy.deepcopy(id2models)
        self.prev_global = copy.deepcopy(local_net_avg)
        self.n_round += 1

        # normalized `feature` matrix and pca decomposition
        logger.info('[GuardFL] user_idx = {}, model norms = {}'.format(
            ', '.join([str(i) for i in g_user_indices]),
            ', '.join(['{:.2f}'.format(i) for i in self.features[g_user_indices][:, 0].tolist()])
        ))
        preprocessed_features = self.features
        if preprocessed_features.shape[0] >= 128 and preprocessed_features.shape[1] >= 128:
            preprocessed_features = pca_decomposition(preprocessed_features, n_components=128)
        elif preprocessed_features.shape[0] >= 64 and preprocessed_features.shape[1] >= 64:
            preprocessed_features = pca_decomposition(preprocessed_features, n_components=64)
        elif preprocessed_features.shape[0] >= 32 and preprocessed_features.shape[1] >= 32:
            preprocessed_features = pca_decomposition(preprocessed_features, n_components=32)
        features = np.ascontiguousarray(preprocessed_features[g_user_indices], dtype=np.float32)

        # adj feature
        adj_matrix = np.ascontiguousarray(self.adj_matrix[g_user_indices][:, g_user_indices], dtype=np.float32)

        logger.info('\nExtracted Features')
        n_size = adj_matrix.shape[0]
        for i in range(n_size):
            logger.info(', '.join(['{:.4f}'.format(adj_matrix[i, j]) for j in range(n_size)]))
        logger.info('\n\n')

        # =========================================== Original Settings ===========================================
        # speculate the number of clusters (dynamic)
        min_cluster_sz = 2
        cluster_model = hdbscan.HDBSCAN(min_cluster_sz, min_samples=1)
        cluster_model.fit(features)
        n_clusters = max(2, min(max(2, int(np.max(cluster_model.labels_) + 1)), len(g_user_indices) // 2 - 1))
        logger.info("[GuardFL] The defined number of cluster is {}".format(n_clusters))

        # init model
        if self.model is None:
            self.kwargs["num_features"] = features.shape[1]
            self.kwargs["num_neurons"] = features.shape[1] // 4
            self.kwargs["embedding_size"] = features.shape[1] // 8
            self.model = ReDGAE(**self.kwargs)
            self.model = self.model.to(device)

        if self.n_clusters is None or self.n_clusters != n_clusters:
            self.n_clusters = n_clusters
            self.model.re_init_assignment(n_clusters, device)

        local_round, max_local_round, cluster_id2g_users, cluster_id2num, dists, probs = 0, 2, {}, {}, None, None
        while len(cluster_id2num) < 2 and local_round < max_local_round:

            # introduce some noise to prevent de-generate solutions
            features_tensor = torch.FloatTensor(features).to(device) + torch.randn(features.shape).to(device) * 1e-4
            adj_matrix_tensor = torch.FloatTensor(adj_matrix).to(device) + torch.randn(adj_matrix.shape).to(device) * 1e-4

            adj, adj_label, normalized_adj = self.preprocess_adj_matrix_on_graph(adj_matrix_tensor)

            self.model.pretrain(normalized_adj, features_tensor, adj_label,
                                self.optimizer, self.epochs_pretrain, self.lr_pretrain)

            cluster_ids, dists, probs = self.model.run_exec(normalized_adj, features_tensor, adj,
                                                            adj_label, self.optimizer, self.epochs_cluster, self.lr_cluster, self.beta1, self.beta2)

            cluster_count = collections.Counter(cluster_ids)
            logger.info('[GuardFL] The cluster assignment = {}'.format(cluster_count))

            if len(cluster_id2num) > 0:
                cluster_id2g_users, cluster_id2num = {}, {}
            for gui, cluster_id in zip(g_user_indices, cluster_ids):
                if cluster_id not in cluster_id2g_users:
                    cluster_id2g_users[cluster_id] = []
                cluster_id2g_users[cluster_id].append(gui)
                cluster_id2num[cluster_id] = len(cluster_id2g_users[cluster_id])

            local_round += 1

        # # =========================================== HDBSCAN ===========================================
        # total_client = len(client_models)
        # min_cluster_sz = int(total_client / 2 + 1)
        # cluster_model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_sz, min_samples=1, allow_single_cluster=True)
        # cluster_model.fit(features)
        # cluster_ids = cluster_model.labels_
        #
        # cluster_id2centers = {}
        # for cluster_id in np.unique(cluster_ids):
        #     cluster_id2centers[cluster_id] = np.mean(features[cluster_ids == cluster_id], axis=0)
        # dists = []
        # for idx, cluster_id in enumerate(cluster_ids):
        #     dist = np.linalg.norm(features[idx] - cluster_id2centers[cluster_id], ord=2, keepdims=True).item()
        #     dists.append(dist)
        # probs = [1.0] * len(dists)
        #
        # cluster_id2g_users, cluster_id2num = {}, {}
        # for gui, cluster_id in zip(g_user_indices, cluster_ids):
        #     if cluster_id not in cluster_id2g_users:
        #         cluster_id2g_users[cluster_id] = []
        #     cluster_id2g_users[cluster_id].append(gui)
        #     cluster_id2num[cluster_id] = len(cluster_id2g_users[cluster_id])

        # # =========================================== Spectral Clustering ===========================================
        # from sklearn.cluster import SpectralClustering
        #
        # total_client = len(client_models)
        # cluster_model = SpectralClustering(n_clusters=2, n_init=1027)
        # cluster_model.fit(features)
        # cluster_ids = cluster_model.labels_
        #
        # cluster_id2centers = {}
        # for cluster_id in np.unique(cluster_ids):
        #     cluster_id2centers[cluster_id] = np.mean(features[cluster_ids == cluster_id], axis=0)
        # dists = []
        # for idx, cluster_id in enumerate(cluster_ids):
        #     dist = np.linalg.norm(features[idx] - cluster_id2centers[cluster_id], ord=2, keepdims=True).item()
        #     dists.append(dist)
        # probs = [1.0] * len(dists)
        #
        # cluster_id2g_users, cluster_id2num = {}, {}
        # for gui, cluster_id in zip(g_user_indices, cluster_ids):
        #     if cluster_id not in cluster_id2g_users:
        #         cluster_id2g_users[cluster_id] = []
        #     cluster_id2g_users[cluster_id].append(gui)
        #     cluster_id2num[cluster_id] = len(cluster_id2g_users[cluster_id])

        # JUST FRO DEBUGGING
        for cluster_id in cluster_id2g_users:
            logger.info('[GuardFL] Cluster ID = {}@Client IDs = {}'.format(
                cluster_id,
                ', '.join([str(i) for i in cluster_id2g_users[cluster_id]]),
            ))

        # There are three scenarios
        # - The cluster with the maximal size is benign (mostly)
        # - The cluster with the maximal size is malicious (mostly)
        # - There are two clusters with the maximal size, or there is only one cluster

        cluster_id2prob = {}
        for cluster_id in cluster_id2g_users:
            prob = 0.
            for gui in cluster_id2g_users[cluster_id]:
                prob += self.clients_benign_scores[gui]
            cluster_id2prob[cluster_id] = prob
        cluster_stats = np.array(
            [
                [
                    cluster_id,
                    cluster_id2num[cluster_id],
                    # removing benign score
                    # cluster_id2num[cluster_id] / len(local_client_models)
                    self.kappa4 * cluster_id2num[cluster_id] / len(local_client_models) + cluster_id2prob[cluster_id] / cluster_id2num[cluster_id]
                ]
                for cluster_id in cluster_id2num
            ], dtype=np.float32
        )

        # ----------------------- normalize clients model norms [begin] ----------------------------
        self.median_grad_norm = self.median_grad_norm * (self.n_round - 1) / self.n_round + np.median(client_model_grad_norms) / self.n_round
        self.median_model_norm = self.median_model_norm * (self.n_round - 1) / self.n_round + np.median(client_model_norms) / self.n_round
        logger.info('[GuardFL] Median Gradient Norm of Client Models = {:.4f}@Smoothed Median Gradient Norm of Client Models = {:.4f}'.format(
            np.median(client_model_grad_norms),
            self.median_grad_norm
        ))
        n_local_client_models, n_client_model_grad_norms = [], []
        vec_net_avg = vectorize_params(local_net_avg)
        for idx, local_model in enumerate(local_client_models):
            n_local_model = []
            for param0, param1 in zip(local_net_avg, local_model):
                n_local_model.append(param0 + (param1 - param0) * min(1.0, self.median_grad_norm / client_model_grad_norms[idx]))
            n_local_client_models.append(n_local_model)
            n_client_model_grad_norms.append(
                np.linalg.norm(vectorize_params(n_local_model).reshape(-1) - vec_net_avg, ord=2, keepdims=True).item()
            )
        del vec_net_avg
        local_client_models = n_local_client_models
        client_model_grad_norms = n_client_model_grad_norms
        # ------------------------ normalize clients model norms [end] -----------------------------

        # --------------------------- pick up benign clients [begin] ------------------------------
        max_cs_idx = np.argmax(cluster_stats[:, 2], axis=0)
        max_cs_cluster_id = cluster_stats[:, 0][max_cs_idx]

        g_user_id2idx = {gui: i for i, gui in enumerate(g_user_indices)}
        client_model_dists = [dists[g_user_id2idx[gui]] for gui in cluster_id2g_users[max_cs_cluster_id]]
        filtered_local_client_models = [local_client_models[g_user_id2idx[gui]] for gui in cluster_id2g_users[max_cs_cluster_id]]
        filtered_local_model_grad_norms = [client_model_grad_norms[g_user_id2idx[gui]] for gui in cluster_id2g_users[max_cs_cluster_id]]

        # take top-median (scores and distances) and prevent malicious clients from being chosen
        client_model_dists = np.array(client_model_dists)
        client_model_scores = np.array([self.clients_benign_scores[gui] for gui in cluster_id2g_users[max_cs_cluster_id]])
        dist_thresh = np.quantile(client_model_dists, q=0.75)
        score_thresh = np.quantile(client_model_scores, q=0.25)
        # removing benign score
        # mask = (client_model_dists <= dist_thresh)
        mask = (client_model_dists <= dist_thresh) & (client_model_scores >= score_thresh)
        # mask = np.ones_like(client_model_dists, dtype=bool)
        benign_client_model_dists = client_model_dists[mask].tolist()
        benign_guis = np.array(cluster_id2g_users[max_cs_cluster_id])[mask].tolist()
        benign_local_client_models = np.array(filtered_local_client_models, dtype=object)[mask].tolist()
        benign_local_client_model_grad_norm = np.array(filtered_local_model_grad_norms, dtype=object)[mask].tolist()

        # JUST FRO DEBUGGING
        for idx in range(cluster_stats.shape[0]):
            logger.info('[GuardFL] Cluster ID = {}@Cluster Num = {}@Cluster Benign Scores = {}'.format(
                cluster_stats[idx][0], cluster_stats[idx][1], cluster_stats[idx][2]
            ))

        # --------------------------- pick up benign clients [end] ------------------------------

        # ------------------------ pick up malicious clients [begin] ----------------------------
        # take second-size cluster as malicious clients
        min_cg = np.min(cluster_stats[:, 2], axis=0)
        min_cg_idx = (cluster_stats[:, 2] == min_cg).reshape(-1)
        malicious_cluster_ids = cluster_stats[:, 0][min_cg_idx].tolist()
        malicious_guis = [gui for cluster_id in malicious_cluster_ids for gui in cluster_id2g_users[cluster_id]]
        malicious_local_client_models = [local_client_models[g_user_id2idx[gui]] for gui in malicious_guis]
        malicious_local_client_model_grad_norm = [client_model_grad_norms[g_user_id2idx[gui]] for gui in malicious_guis]

        # JUST FRO DEBUGGING
        logger.info('[GuardFL] Suspect Malicious Client IDs = {}'.format(
            ', '.join([str(i) for i in malicious_guis])
        ))
        # ------------------------ pick up malicious clients [end] ----------------------------

        # if len(malicious_guis) == len(client_models):
        #     logger.info('Suspect All Clients Are Malicious')
        #     return [net_avg], [1.0]

        # if len(malicious_guis) == len(client_models):
        #     logger.info('Suspect All Clients Are Benign')
        #     benign_global_model, model_weights = self.aggregate_model(
        #         benign_local_client_models, local_net_avg, benign_client_model_dists, benign_local_client_model_grad_norm
        #     )
        #     next_global_model_params = benign_global_model
        #     malicious_guis = []
        # else:

        benign_global_model, model_weights = self.aggregate_model(
            benign_local_client_models, local_net_avg, benign_client_model_dists, benign_local_client_model_grad_norm
        )
        malicious_global_model, _ = self.aggregate_model(
            malicious_local_client_models, local_net_avg, None, malicious_local_client_model_grad_norm
        )
        if malicious_global_model is not None and benign_global_model is not None and len(malicious_global_model) == len(benign_global_model):
            next_global_model_params = []
            # malicious scores mostly are negative
            malicious_scores = np.sum([abs(self.clients_benign_scores[gui]) for gui in malicious_guis])
            total_scores = np.sum([abs(self.clients_benign_scores[gui]) for gui in benign_guis]) + malicious_scores
            benign_grad_norm = np.linalg.norm(
                vectorize_params(benign_global_model).reshape(-1) - vectorize_params(local_net_avg).reshape(-1), ord=2, keepdims=True
            )
            malicious_grad_norm = np.linalg.norm(
                vectorize_params(malicious_global_model).reshape(-1) - vectorize_params(local_net_avg).reshape(-1), ord=2, keepdims=True
            )
            logger.info('[GuardFL] Malicious Model Gradient Norm = {:.4f}@Benign Model Gradient Norm = {:.4f}'.format(
                malicious_grad_norm.item(), benign_grad_norm.item())
            )
            ratio = min(1.0, benign_grad_norm / malicious_grad_norm)
            malicious_weight = 1e-2 * (1.0 + malicious_scores / (total_scores + 1e-6)) * np.log(1. + self.median_model_norm)
            for param0, param1, param2 in zip(local_net_avg, benign_global_model, malicious_global_model):
                next_global_model_params.append(
                    param1 + malicious_weight * (param1 - (param0 + ratio * (param2 - param0)))
                )
        else:
            next_global_model_params = benign_global_model

        logger.info('[GuardFL] Client IDs = {}@Previous Benign Client Scores = {}'.format(
            ', '.join([str(i) for i in g_user_indices]),
            ', '.join(['{:.4f}'.format(self.clients_benign_scores[i]) for i in g_user_indices]),
        ))

        # smooth probabilities
        benign_gui2idx = {gui: idx for idx, gui in enumerate(benign_guis)}
        for gui in g_user_id2idx:
            idx = g_user_id2idx[gui]
            if gui in benign_guis:
                self.clients_benign_scores[gui] = self.clients_benign_scores[gui] + \
                                                  self.kappa3 * abs(self.clients_benign_scores[gui]) * model_weights[benign_gui2idx[gui]] * probs[idx]
            elif gui in malicious_guis:
                self.clients_benign_scores[gui] = self.clients_benign_scores[gui] - self.kappa3 * abs(self.clients_benign_scores[gui])

        # mean_score, std_score = np.mean(self.clients_benign_scores), np.std(self.clients_benign_scores)
        # scores = np.array(self.clients_benign_scores, dtype=np.float32)
        # self.clients_benign_scores = np.array((scores - mean_score) / (std_score + 1e-6)).tolist()

        scores = np.array(self.clients_benign_scores, dtype=np.float32)
        self.clients_benign_scores = np.tanh(scores).tolist()

        logger.info('[GuardFL] Client IDs = {}@Benign Client Scores = {}'.format(
            ', '.join([str(i) for i in g_user_indices]),
            ', '.join(['{:.4f}'.format(self.clients_benign_scores[i]) for i in g_user_indices]),
        ))

        # constrain the norm of aggregate model
        next_global_model = copy.deepcopy(net_avg)
        if next_global_model_params is not None and len(next_global_model_params) != 0:
            minimal_norm = np.min(benign_local_client_model_grad_norm)
            next_global_norm = np.linalg.norm(
                vectorize_params(next_global_model_params).reshape(-1) - vectorize_params(local_net_avg).reshape(-1), ord=2, keepdims=True
            ).item()
            if next_global_norm > minimal_norm:
                for idx in range(len(next_global_model_params)):
                    next_global_model_params[idx] = local_net_avg[idx] + \
                                                    (next_global_model_params[idx] - local_net_avg[idx]) * min(minimal_norm / next_global_norm, 1.0)

            for idx, p in enumerate(next_global_model.parameters()):
                p.data = torch.FloatTensor(next_global_model_params[idx]).to(device)

        # JUST FRO DEBUGGING
        logger.info('[GuardFL] The number of clients = {}@Malicious Client Ids = [{}]'.format(
            len(benign_local_client_models),
            ', '.join([str(i) for i in selected_attackers]),
        ))
        logger.info('[GuardFL] Client Ids = [{}]@Filtered Client Ids = [{}]@Client Weights = [{}]'.format(
            ', '.join([str(i) for i in cluster_id2g_users[max_cs_cluster_id]]),
            ', '.join([str(i) for i in benign_guis]),
            ', '.join(['{:.4f}'.format(i) for i in model_weights])
        ))

        return [next_global_model], [1.0]

    @staticmethod
    def aggregate_model(client_models, net_avg, model_dists, grad_norms):
        # amplify/diminish influence of clients models by intra-class distance

        if model_dists is not None and len(model_dists) == 0:
            return None, []
        model_weights, next_global_model_params = [], None
        if model_dists is not None:
            min_dist, max_dist = np.min(model_dists), np.max(model_dists)
            model_weights = (max_dist - model_dists) / (max_dist - min_dist + 1e-6)
        else:
            model_weights = [1. for _ in range(len(client_models))]

        # preventing replacement attack
        median_norm = np.median(grad_norms)
        for idx, grad_norm in enumerate(grad_norms):
            ratio = min(1.0, median_norm / grad_norm)
            model_weights[idx] *= ratio

        if model_dists is None:
            logger.info('[GuardFL] Malicious Model Gradient Norms = {}@Malicious Median Model Gradient Norm = {:.4f}'.format(
                ', '.join(['{:.4f}'.format(grad_norms[i]) for i in range(len(grad_norms))]),
                median_norm
            ))
        else:
            logger.info('[GuardFL] Benign Model Gradient Norms = {}@Benign Median Model Gradient Norm = {:.4f}'.format(
                ', '.join(['{:.4f}'.format(grad_norms[i]) for i in range(len(grad_norms))]),
                median_norm
            ))

        for idx, local_model in enumerate(client_models):
            params = []
            for p0, p1 in zip(net_avg, local_model):
                grad = p1 - p0
                p = p0 + grad * model_weights[idx]
                params.append(p / len(client_models))

            if next_global_model_params is None:
                next_global_model_params = params
            else:
                for i, p in enumerate(params):
                    next_global_model_params[i] += p
        return next_global_model_params, model_weights
