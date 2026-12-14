import torch


class AverageMeter(object):
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val*n
        self.count += n
        self.avg = self.sum/self.count

    def __str__(self):
        fmtstr = '{name}: {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


@torch.no_grad()
def accuracy(output, target):
    """Computes the accuracy of the model's predictions."""
    predicted = output.argmax(dim=1)
    # each row holds one sample's scores for digits 0 -> 9
    # taking the argmax gives the index of the highest score,
    # which is also the predicted digit, provided by the model.

    # Divide the integer count once, keeping full precision for weighted averages.
    correct = (predicted == target).sum().item()
    return correct / target.numel()
