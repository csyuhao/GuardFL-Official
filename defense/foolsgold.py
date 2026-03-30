import pdb

import numpy as np
import torch
import sklearn.metrics.pairwise as smp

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


class FoolsGold(Defense):
    """
    We re-implement FoolsGold defense by extended the original
    work at https://github.com/DistributedML/FoolsGold
    """

    def __init__(self, num_clients, num_features, num_classes, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_clients = num_clients
        self.n_features = num_features
        self.n_classes = num_classes

    @staticmethod
    def get_cos_similarity(full_deltas):
        """
        Returns the pairwise cosine similarity of clients gradients
        """
        if True in np.isnan(full_deltas):
            pdb.set_trace()
        return smp.cosine_similarity(full_deltas)

    @staticmethod
    def importanceFeatureMapGlobal(model):
        # aggregate = np.abs(np.sum( np.reshape(model, (10, 784)), axis=0))
        # aggregate = aggregate / np.linalg.norm(aggregate)
        # return np.repeat(aggregate, 10)
        return np.abs(model) / np.sum(np.abs(model))

    def importanceFeatureMapLocal(self, model, topk_prop=0.5):
        # model: np arr
        d = self.n_features  # dim of flatten weight
        class_d = int(d / self.n_classes)

        M = model.copy()
        M = np.reshape(M, (self.n_classes, class_d))

        # #Take abs?
        # M = np.abs(M)

        for i in range(self.n_classes):
            if M[i].sum() == 0:
                pdb.set_trace()
            M[i] = np.abs(M[i] - M[i].mean())

            M[i] = M[i] / M[i].sum()

            # Top k of 784
            topk = int(class_d * topk_prop)
            sig_features_idx = np.argpartition(M[i], -topk)[0: -topk]
            M[i][sig_features_idx] = 0

        return M.flatten()

    def importanceFeatureHard(self, model, topk_prop=0.5):

        class_d = int(self.n_features / self.n_classes)

        M = np.reshape(model, (self.n_classes, class_d))
        importantFeatures = np.ones((self.n_classes, class_d))
        # Top k of 784
        topk = int(class_d * topk_prop)
        for i in range(self.n_classes):
            sig_features_idx = np.argpartition(M[i], -topk)[0:-topk]
            importantFeatures[i][sig_features_idx] = 0
        return importantFeatures.flatten()

    @staticmethod
    def get_krum_scores(X, group_size):

        krum_scores = np.zeros(len(X))

        # Calculate distances
        distances = np.sum(X ** 2, axis=1)[:, None] + np.sum(
            X ** 2, axis=1)[None] - 2 * np.dot(X, X.T)

        for i in range(len(X)):
            krum_scores[i] = np.sum(np.sort(distances[i])[1:(group_size - 1)])

        return krum_scores

    def foolsgold(self, this_delta, summed_deltas, sig_features_idx,
                  iter, model, topk_prop=0, importance=False, importanceHard=False, clip=0):
        epsilon = 1e-5
        # Take all the features of sig_features_idx for each clients
        sd = summed_deltas.copy()
        sig_filtered_deltas = np.take(sd, sig_features_idx, axis=1)

        importantFeatures = None
        if importance or importanceHard:
            if importance:
                # smooth version of importance features
                importantFeatures = self.importanceFeatureMapLocal(model, topk_prop)
            if importanceHard:
                # hard version of important features
                importantFeatures = self.importanceFeatureHard(model, topk_prop)
            for i in range(self.n_clients):
                sig_filtered_deltas[i] = np.multiply(sig_filtered_deltas[i], importantFeatures)
        N, _ = sig_filtered_deltas.shape
        cs = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                if i == j:
                    cs[i, i] = 1
                    continue
                if cs[i, j] != 0 and cs[j, i] != 0:
                    continue
                dot_i = sig_filtered_deltas[i][np.newaxis, :] @ sig_filtered_deltas[j][:, np.newaxis]
                norm_mul = np.linalg.norm(sig_filtered_deltas[i]) * np.linalg.norm(sig_filtered_deltas[j])
                cs[i, j] = cs[j, i] = dot_i / norm_mul

        cs = cs - np.eye(N)
        # Pardoning: re-weight by the max value seen
        maxcs = np.max(cs, axis=1) + epsilon
        for i in range(self.n_clients):
            for j in range(self.n_clients):
                if i == j:
                    continue
                if maxcs[i] < maxcs[j]:
                    cs[i][j] = cs[i][j] * maxcs[i] / maxcs[j]

        wv = 1 - (np.max(cs, axis=1))
        wv[wv > 1] = 1
        wv[wv < 0] = 0
        wv = wv / np.max(wv)

        wv[(wv == 1)] = .99

        # Logit function
        wv = (np.log((wv / (1 - wv)) + epsilon) + 0.5)
        wv[(np.isinf(wv) + wv > 1)] = 1
        wv[(wv < 0)] = 0

        if clip != 0:
            # Augment onto krum
            scores = self.get_krum_scores(this_delta, self.n_clients - clip)
            bad_idx = np.argpartition(scores, self.n_clients - clip)[(self.n_clients - clip):self.n_clients]

            # Filter out the highest krum scores
            wv[bad_idx] = 0

        avg_updates = np.average(this_delta, axis=0, weights=wv)
        return avg_updates

    def exec(self, client_models, *args, **kwargs):
        """
        Aggregates history of gradient directions
        """

        delta, summed_deltas, net_avg, r, device = kwargs['delta'], kwargs['summed_deltas'],\
            kwargs['net_avg'], kwargs['r'], kwargs['device']

        logger.info(f"START Aggregating history of gradient directions")
        # vectorize_nets = [vectorize_net(cm).detach().cpu().numpy() for cm in client_models]
        vectorize_avg_net = vectorize_net(net_avg).detach().cpu().numpy()

        logger.info(f"historical_local_updates.shape is: {summed_deltas.shape}")
        flatten_net_avg = vectorize_net(net_avg).detach().cpu().numpy()

        # Significant features filter, the top k biggest weights
        topk = int(self.n_features / 2)
        sig_features_idx = np.argpartition(flatten_net_avg, -topk)[-topk:]
        sig_features_idx = np.arange(self.n_features)
        avg_delta = self.foolsgold(delta, summed_deltas, sig_features_idx, r, vectorize_avg_net, clip=0)
        avg_vector_net = vectorize_avg_net + avg_delta
        final_net = client_models[0]
        load_model_weight(final_net, torch.from_numpy(avg_vector_net.astype(np.float32)).to(device))
        return [final_net], [1.0]
