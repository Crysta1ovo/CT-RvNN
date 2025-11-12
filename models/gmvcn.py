import torch
import torch.nn as nn 
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class TDrumorGCN(torch.nn.Module):
    def __init__(self, args):
        super(TDrumorGCN, self).__init__()
        self.conv1 = GCNConv(args.input_dim, args.hidden_dim)
        self.conv2 = GCNConv(args.hidden_dim, args.output_dim)
        self.device = args.device

    def forward(self, data):
        x, edge_index = data.x.to(self.device), data.TD_edge_index.to(self.device)
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        return x


class BUrumorGCN(torch.nn.Module):
    def __init__(self, args):
        super(BUrumorGCN, self).__init__()
        self.conv1 = GCNConv(args.input_dim, args.hidden_dim)
        self.conv2 = GCNConv(args.hidden_dim, args.output_dim)
        self.device = args.device

    def forward(self, data):
        x, edge_index = data.x.to(self.device), data.BU_edge_index.to(self.device)
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        return x
        

class Co_CNN(nn.Module):
    def __init__(self, args, channel=2):
        super(Co_CNN, self).__init__()
        self.args = args
        self.convs = nn.ModuleList([nn.Conv2d(channel, args.Knum, (int(K), args.output_dim)) for K in args.Ks])
        
    def forward(self, x, batch):
        batch_size = max(batch) + 1
        hub = []
        mask = torch.tensor([True])
        first = 0
        second = 0
        x = x.permute(1, 0, 2)
        for batch_idx in range(batch_size):
            index = torch.eq(batch, batch_idx).cpu()
            first = second
            count = 0
            for j in index:
                if j == mask:
                    count += 1
            second = first + count
            x_batch = x[first:second]
            x_batch = x_batch.permute(1, 0, 2)
            x_batch = x_batch.unsqueeze(0)
            x_batch = [F.relu(conv(x_batch)).squeeze(3) for conv in self.convs]
            x_batch = [F.max_pool1d(line, line.size(2)).squeeze(2) for line in x_batch]
            x_batch = torch.cat(x_batch, 1)
            hub.append(x_batch)
            
        x_new = torch.cat(hub, 0)

        return x_new
       
        
class GMVCN(torch.nn.Module):
    def __init__(self, args):
        super(GMVCN, self).__init__()
        self.TDrumorGCN = TDrumorGCN(args)
        self.BUrumorGCN = BUrumorGCN(args)
        self.co_CNN = Co_CNN(args)
        self.fc = torch.nn.Linear(args.Knum * len(args.Ks), args.num_labels)
    
    def forward(self, data):
        TD_x = self.TDrumorGCN(data).unsqueeze(0)
        BU_x = self.BUrumorGCN(data).unsqueeze(0)
        x = torch.cat([BU_x, TD_x], dim=0)
        x = self.co_CNN(x, data.batch)
            
        x = self.fc(x)

        return x
    