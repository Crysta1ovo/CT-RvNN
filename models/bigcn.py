import torch
from torch_scatter import scatter_mean
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import copy


class TDrumorGCN(torch.nn.Module):
    def __init__(self, args):
        super(TDrumorGCN, self).__init__()
        self.conv1 = GCNConv(args.input_dim, args.hidden_dim)
        self.conv2 = GCNConv(args.input_dim + args.hidden_dim, args.output_dim)
        self.device = args.device

    def forward(self, data):
        x, edge_index = data.x.to(self.device), data.TD_edge_index.to(self.device)
        x1 = copy.copy(x)
        x = self.conv1(x, edge_index)
        x2 = copy.copy(x)
        root_index = data.root_index
        root_features = torch.zeros(len(data.batch), x1.size(1)).to(self.device)
        batch_size = root_index.size(0)
        for batch_idx in range(batch_size):
            idxs = torch.eq(data.batch, batch_idx)
            root_features[idxs] = x1[root_index[batch_idx]]
        x = torch.cat([x, root_features], dim=1)

        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        root_features = torch.zeros(len(data.batch), x2.size(1)).to(self.device)
        for batch_idx in range(batch_size):
            idxs = torch.eq(data.batch, batch_idx)
            root_features[idxs] = x2[root_index[batch_idx]]
        x = torch.cat([x, root_features], dim=1)
        x= scatter_mean(x, data.batch.to(self.device), dim=0)

        return x


class BUrumorGCN(torch.nn.Module):
    def __init__(self,args):
        super(BUrumorGCN, self).__init__()
        self.conv1 = GCNConv(args.input_dim, args.hidden_dim)
        self.conv2 = GCNConv(args.input_dim + args.hidden_dim, args.output_dim)
        self.device = args.device

    def forward(self, data):
        x, edge_index = data.x.to(self.device), data.BU_edge_index.to(self.device)
        x1 = copy.copy(x)
        x = self.conv1(x, edge_index)
        x2 = copy.copy(x)

        root_index = data.root_index
        root_features = torch.zeros(len(data.batch), x1.size(1)).to(self.device)
        batch_size = root_index.size(0)
        for batch_idx in range(batch_size):
            idxs = torch.eq(data.batch, batch_idx)
            root_features[idxs] = x1[root_index[batch_idx]]
        x = torch.cat([x, root_features], dim=1)

        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        root_features = torch.zeros(len(data.batch), x2.size(1)).to(self.device)
        for batch_idx in range(batch_size):
            idxs = torch.eq(data.batch, batch_idx)
            root_features[idxs] = x2[root_index[batch_idx]]
        x = torch.cat([x, root_features], dim=1)
        x= scatter_mean(x, data.batch.to(self.device), dim=0)

        return x


class BiGCN(torch.nn.Module):
    def __init__(self, args):
        super(BiGCN, self).__init__()
        self.TDrumorGCN = TDrumorGCN(args)
        self.BUrumorGCN = BUrumorGCN(args)
        self.fc = torch.nn.Linear((args.hidden_dim + args.output_dim) * 2, args.num_labels)

    def forward(self, data):
        TD_x = self.TDrumorGCN(data)
        BU_x = self.BUrumorGCN(data)
        x = torch.cat([BU_x, TD_x], dim=1)
        x = self.fc(x)
        
        return x
