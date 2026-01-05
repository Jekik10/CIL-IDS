import torch.nn as nn


class CILModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super(CILModel, self).__init__()

        # simple MLP feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU()
        )

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        features = self.feature_extractor(x)
        out = self.classifier(features)
        return out

    def increment_classifier(self, num_new_classes):
        """Increment the classifier to accommodate new classes."""
        device = next(self.parameters()).device

        old_classifier = self.classifier
        old_num_classes = old_classifier.out_features
        new_num_classes = old_num_classes + num_new_classes

        # create a new linear layer with the updated number of classes
        new_classifier = nn.Linear(old_classifier.in_features, new_num_classes)

        # copy the weights and biases from the old classifier
        new_classifier.weight.data[:old_num_classes] = old_classifier.weight.data
        new_classifier.bias.data[:old_num_classes] = old_classifier.bias.data

        # replace classifier
        self.classifier = new_classifier.to(device)
