import torch
import numpy as np
import learn2learn as l2l
import visdom
import os
import matplotlib.pyplot as plt
import pickle
import random
import torch.nn.functional as F
import torch.nn.init as init
import scipy
import math
from sklearn.manifold import TSNE
from matplotlib.colors import ListedColormap
import pandas as pd
import seaborn as sns
from model import Feature_extractor
from data import *
device = torch.device('cuda')

class GAHPPN(object):
    def __init__(self, train_ways, train_shots, test_ways, test_shots):
        self.model = Feature_extractor(1, 24).to(device) 
        self.ways = train_ways
        self.shots = train_shots
        self.test_ways = test_ways
        self.test_shots = test_shots
        self.losses = []
        self.accuracies = []
        self.param = 1e-6
        self.param_a_loss = 1e-2
        self.Epochs = 1
        self.Episode = 10
        self.a_raw = torch.nn.Parameter(torch.rand((), device=device), requires_grad=True)
        self.case = True

    @property
    def a(self):
        return torch.clamp(torch.relu(self.a_raw), min=1e-6)

    def build_tasks(self, mode, ways, shots, num_tasks, filter_labels):
        dataset = l2l.data.MetaDataset(Meta_Dataset(mode=mode))
        new_ways = len(filter_labels) if filter_labels is not None else ways
        assert shots * 2 * new_ways <= dataset.__len__() // ways * new_ways, "Reduce the number of shots!"
        tasks = l2l.data.TaskDataset(dataset, task_transforms=[
            l2l.data.transforms.FusedNWaysKShots(dataset, new_ways, 2 * shots, filter_labels=filter_labels),
            l2l.data.transforms.LoadData(dataset),
            l2l.data.transforms.RemapLabels(dataset, shuffle=True),
            l2l.data.transforms.ConsecutiveLabels(dataset),
        ], num_tasks=num_tasks)
        return tasks

    def fast_adapt(self, batch, learner, loss, shots, ways):
        data, labels = batch
        data, labels = data.to(device), labels.to(device)
        sort = torch.sort(labels)
        data = data.squeeze(0)[sort.indices].squeeze(0)
        labels = labels.squeeze(0)[sort.indices].squeeze(0)
        query_num = shots
        support_indices = np.zeros(data.size(0), dtype=bool)
        selection = np.arange(ways) * (shots + query_num)
        for offset in range(shots):
            support_indices[selection + offset] = True
        query_indices = torch.from_numpy(~support_indices).to(device)
        support_indices = torch.from_numpy(support_indices).to(device)
        support_data = data[support_indices]
        query_data = data[query_indices]
        support_labels = labels[support_indices].long()
        query_labels = labels[query_indices].long()
        support_embeddings = learner(support_data)
        support_embeddings = support_embeddings.unsqueeze(-1)  # (n, d, 1)
        support_projections = torch.bmm(support_embeddings, support_embeddings.transpose(1, 2))  # (n, d, d)
        d = support_projections.shape[-1]
        if self.case:
            pairwise_distances = self.compute_pairwise_distances(support_projections)
            epsilon = 1e-9
            std_dist = pairwise_distances.std() + epsilon
            initial_a = 1.0 / std_dist
            self.a_raw.data = initial_a.detach().clone()
            self.case = False
        support_embeddings = learner(support_data)
        support_embeddings = support_embeddings.unsqueeze(-1)
        support_projections = torch.bmm(support_embeddings, support_embeddings.transpose(1, 2))
        support_projections_reshaped = support_projections.view(ways, shots, d, d)
        prototype = self.compute_riemannian_mean(support_projections_reshaped)
        query_embeddings = learner(query_data)
        query_embeddings = query_embeddings.unsqueeze(-1)
        query_projections = torch.bmm(query_embeddings, query_embeddings.transpose(1, 2))
        logits = []
        for query_proj in query_projections:
            distances = []
            for class_proto in prototype:
                distance = self.distance(query_proj, class_proto)
                distances.append(distance)
            logits.append(torch.stack(distances))
        logits = torch.stack(logits).neg().to(device)
        loss_classification = loss(logits, query_labels)
        acc = accuracy(logits, query_labels)
        loss_adapt = 0
        inner_class_loss = 0
        for i, mean in enumerate(prototype):
            selected_projections = support_projections[support_labels == i]
            for P in selected_projections:
                inner_class_loss += (self.distance(P, mean)) ** 2
        inter_class_loss = 0
        for i in range(len(prototype)):
            for j in range(i + 1, len(prototype)):
                inter_class_loss += (self.distance(prototype[i], prototype[j])) ** 2
        loss_adapt = (inner_class_loss / shots) / inter_class_loss
        loss_total = loss_adapt + 0.5 * loss_classification
        return loss_total, acc

    def compute_pairwise_distances(self, projections):
        n = projections.size(0)
        distances = []
        for i in range(n):
            for j in range(i+1, n):
                dist = self.Fro(projections[i], projections[j])
                distances.append(dist)
        return torch.stack(distances) if distances else torch.tensor([0.0]).to(device)

    def compute_riemannian_mean(self, support_projections, max_iter=100, tol=1e-3):
        support_projections = support_projections.to(device)
        ways, shots, d, _ = support_projections.shape
        prototype = support_projections.mean(dim=1)  
        updated_prototype = prototype.clone()      
        for e in range(max_iter):
            for i in range(ways):
                distances = torch.stack([
                    self.Fro(prototype[i], support_projections[i, j])
                    for j in range(shots)
                ]).to(device)
                weights = self.weights_compute(distances)
                weighted_sum = torch.sum(support_projections[i] * weights.view(-1, 1, 1), dim=0)
                updated_prototype[i] = weighted_sum / weights.sum()
            diff = torch.norm(updated_prototype - prototype)
            if diff < tol:
                break            
            prototype = updated_prototype.clone()      
        return prototype
    def weights_compute(self, x):
        epsilon = 1e-9
        return (self.a * torch.exp(self.a * x)) / (2 * (x + epsilon))

    def Fro(self, P_a1, P_a2):
        diff = P_a1 - P_a2
        return torch.norm(diff, p='fro')

    def distance(self, P_a1, P_a2):
        diff = P_a1 - P_a2
        distance_norm = torch.norm(diff, p='fro')
        return ((torch.exp(self.a * distance_norm) - 1) / ((torch.exp(self.a * distance_norm) + 1)))

    def retraction(self, W, eta):
        I = torch.eye(W.size(0), device=W.device)
        A = eta @ W.T - W @ eta.T
        Q = I - 0.5 * A
        Q_inv = torch.linalg.inv(Q)
        W_new = Q_inv @ (I + 0.5 * A) @ W
        return W_new

    def riemannian_grad(self, grad, weight):
        i = torch.eye(weight.size(0), device=weight.device)
        grad_tangent = (i - weight @ weight.t()) @ grad
        return grad_tangent

    def riemannian_update(self, model):
        for name, param in model.named_parameters():
            if 'stiefel_linear.weight' in name:
                grad = param.grad
                weight = param.data
                grad_tangent = self.riemannian_grad(grad, weight)
                eta = -self.param * grad_tangent
                weight_new = self.retraction(weight, eta)
                param.data = weight_new

    def train(self):
        model = self.model
        optimizer = torch.optim.Adam([
            {'params': model.parameters(), 'lr': self.param},
            {'params': self.a_raw, 'lr': self.param_a_loss},
        ])
        loss = torch.nn.CrossEntropyLoss(reduction='mean')
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=1e-1, patience=0, verbose=False)
        train_ways = self.ways
        test_ways = self.test_ways
        print(f"{train_ways}-ways, {self.shots}-shots for training ...")
        print(f"{self.test_ways}-ways, {self.test_shots}-shots for testing ...")
        train_tasks = self.build_tasks('train', train_ways, self.shots, 1000, None)
        test_tasks = self.build_tasks('validation', test_ways, self.test_shots, 200, None)
        Epochs = self.Epochs
        Episode = self.Episode
        for ep in range(Epochs):
            meta_train_error = 0.0
            meta_train_accuracy = 0.0
            meta_test_error = 0.0
            meta_test_accuracy = 0.0
            for i in range(Episode):
                task = train_tasks.sample()
                evaluation_error, evaluation_accuracy = self.fast_adapt(task, model, loss, self.shots, train_ways)
                meta_train_error += evaluation_error.item()
                meta_train_accuracy += evaluation_accuracy.item()
                optimizer.zero_grad()
                evaluation_error.backward()
                self.riemannian_update(model)
                optimizer.step()
            for task in test_tasks:
                evaluation_error, evaluation_accuracy = self.fast_adapt(task, model, loss, self.shots, test_ways)
                meta_test_error += evaluation_error.item()
                meta_test_accuracy += evaluation_accuracy.item()
            lr_scheduler.step(meta_test_accuracy)  
            print('Iteration', ep+1)
            print(f'Meta Train Error: {meta_train_error / Episode: .4f}')
            print(f'Meta Train Accuracy: {meta_train_accuracy / Episode: .4f}')
            print(f'Meta Test Error: {meta_test_error / len(test_tasks): .4f}')
            print(f'Meta Test Accuracy: {meta_test_accuracy / len(test_tasks): .4f}')
            print('\n')

Model = GAHPPN(train_ways=4, train_shots=5, test_ways=5, test_shots=5) 
Model.train() 
