import torch.optim as optim


def create_optimizer(model, lr):
    return optim.Adam(model.parameters(), lr=lr)
