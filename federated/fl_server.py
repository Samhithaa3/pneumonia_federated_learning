import torch

def federated_average(client_weights):
    avg_weights = {}
    for key in client_weights[0].keys():
        avg_weights[key] = sum(w[key] for w in client_weights) / len(client_weights)
    return avg_weights
