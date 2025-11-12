import torch


bold = f"\033[1m"
reset = f"\033[0m"


class Trainer:
    def __init__(self, model, criterion, optimizer, epoch_num):
        self.model = model

        # loss function
        self.criterion = criterion

        # Optimizer
        self.optimizer = optimizer

        # num of epochs
        self.epoch_num = epoch_num

    def fit(self, inputs, targets):
        """
        Updating model trainable parameters in loop for given number of epochs
        """

        # set model in train state.
        # Why this (and model.eval()) is important,
        # we will see when we will train a deep neural network.
        self.model.train()

        # run train loop for given epochs
        for epoch_idx in range(self.epoch_num):

            # reset previously calculated gradient to zero
            self.optimizer.zero_grad()

            # predict probability of class '1'
            preds = self.model(inputs).squeeze(dim=-1)

            # get loss
            loss = self.criterion(preds, targets)

            # calculate gradients
            loss.backward()

            # update parameters with gradient
            self.optimizer.step()

            # Calculate Binary Accuracy.
            pred_cls = (preds.squeeze(dim=-1) > 0.5).int()
            correct = (pred_cls == targets).sum()
            bin_acc = float(correct/len(targets))

            status = f"{f'{bold}[ Epoch: {epoch_idx+1} ]{reset}':=^80}\n"
            status += f"Loss: {loss.item():.4f} Accuracy: {bin_acc:.4f}"
            print(status)
            print("\n")

    def predict(self, inputs):

        # set model in train state.
        self.model.eval()
        # temporarily set requires_grad flag to false
        with torch.no_grad():
            # probability of class one prediction
            preds = self.model(inputs)
        return preds