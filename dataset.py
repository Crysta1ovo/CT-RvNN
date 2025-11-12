from torch.utils.data import Dataset


class TreeDataset(Dataset):
    def __init__(self, trees, labels):
        self.trees = trees
        self.labels = labels

    def __getitem__(self, idx):
        item = {
            'tree': self.trees[idx],
            'label': self.labels[idx]
        }

        return item

    def __len__(self):
        return len(self.labels)
