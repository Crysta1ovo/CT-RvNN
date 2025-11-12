import torch
from torch_scatter import scatter_mean
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import copy
from torch.nn import BatchNorm1d
from collections import OrderedDict


class TDrumorGCN(torch.nn.Module):
    def __init__(self, args):
        super(TDrumorGCN, self).__init__()
        self.args = args
        self.conv1 = GCNConv(args.input_dim, args.hidden_dim)
        self.conv2 = GCNConv(args.input_dim + args.hidden_dim, args.output_dim)
        self.device = args.device

        self.num_features_list = [args.hidden_dim * r for r in [1]]

        def creat_network(self, name):
            layer_list = OrderedDict()
            for l in range(len(self.num_features_list)):
                layer_list[name + 'conv{}'.format(l)] = torch.nn.Conv1d(
                    in_channels=args.hidden_dim,
                    out_channels=args.hidden_dim,
                    kernel_size=1,
                    bias=False)
                layer_list[name + 'norm{}'.format(l)] = torch.nn.BatchNorm1d(num_features=args.hidden_dim)
                layer_list[name + 'relu{}'.format(l)] = torch.nn.LeakyReLU()
            layer_list[name + 'conv_out'] = torch.nn.Conv1d(
                in_channels=args.hidden_dim,
                out_channels=1,
                kernel_size=1)
            
            return layer_list

        self.sim_network = torch.nn.Sequential(creat_network(self, 'sim_val'))
        mod_self = self
        mod_self.num_features_list = [args.hidden_dim]
        self.W_mean = torch.nn.Sequential(creat_network(mod_self, 'W_mean'))
        self.W_bias = torch.nn.Sequential(creat_network(mod_self, 'W_bias'))
        self.B_mean = torch.nn.Sequential(creat_network(mod_self, 'B_mean'))
        self.B_bias = torch.nn.Sequential(creat_network(mod_self, 'B_bias'))
        self.fc1 = torch.nn.Linear(args.hidden_dim, args.edge_num, bias=False)
        self.fc2 = torch.nn.Linear(args.hidden_dim, args.edge_num, bias=False)
        self.dropout = torch.nn.Dropout(args.dropout)
        self.eval_loss = torch.nn.KLDivLoss(reduction='batchmean')
        self.bn1 = BatchNorm1d(args.hidden_dim + args.input_dim)

    def forward(self, data):
        x, edge_index = data.x.to(self.device), data.TD_edge_index.to(self.device)
        x1 = copy.copy(x)
        x = self.conv1(x, edge_index)
        x2 = copy.copy(x)

        if self.args.edge_infer_td:
            edge_loss, edge_pred = self.edge_infer(x, edge_index)
        else:
            edge_loss, edge_pred = None, None

        root_index = data.root_index
        root_features = torch.zeros(len(data.batch), x1.size(1)).to(self.device)
        batch_size = root_index.size(0)
        for batch_idx in range(batch_size):
            idxs = torch.eq(data.batch, batch_idx)
            root_features[idxs] = x1[root_index[batch_idx]]
        x = torch.cat([x, root_features], dim=1)

        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x, edge_index, edge_weight=edge_pred)
        x = F.relu(x)

        root_features = torch.zeros(len(data.batch), x2.size(1)).to(self.device)
        for batch_idx in range(batch_size):
            idxs = torch.eq(data.batch, batch_idx)
            root_features[idxs] = x2[root_index[batch_idx]]
        x = torch.cat([x, root_features], dim=1)

        x = scatter_mean(x, data.batch.to(self.device), dim=0)

        return x, edge_loss

    def edge_infer(self, x, edge_index):
        row, col = edge_index[0], edge_index[1]
        x_i = x[row - 1].unsqueeze(2)
        x_j = x[col - 1].unsqueeze(1)
        x_ij = torch.abs(x_i - x_j)
        sim_val = self.sim_network(x_ij)
        edge_pred = self.fc1(sim_val)
        edge_pred = torch.sigmoid(edge_pred)
        w_mean = self.W_mean(x_ij)
        w_bias = self.W_bias(x_ij)
        b_mean = self.B_mean(x_ij)
        b_bias = self.B_bias(x_ij)
        logit_mean = w_mean * sim_val + b_mean
        logit_var = torch.log((sim_val ** 2) * torch.exp(w_bias) + torch.exp(b_bias))
        edge_y = torch.normal(logit_mean, logit_var)
        edge_y = torch.sigmoid(edge_y)
        edge_y = self.fc2(edge_y)
        logp_x = F.log_softmax(edge_pred, dim=-1)
        p_y = F.softmax(edge_y, dim=-1)
        edge_loss = self.eval_loss(logp_x, p_y)

        return edge_loss, torch.mean(edge_pred, dim=-1).squeeze(1)


class BUrumorGCN(torch.nn.Module):
    def __init__(self, args):
        super(BUrumorGCN, self).__init__()
        self.args = args
        self.conv1 = GCNConv(args.input_dim, args.hidden_dim)
        self.conv2 = GCNConv(args.input_dim + args.hidden_dim, args.output_dim)
        self.device = args.device
        self.num_features_list = [args.hidden_dim * r for r in [1]]

        def creat_network(self, name):
            layer_list = OrderedDict()
            for l in range(len(self.num_features_list)):
                layer_list[name + 'conv{}'.format(l)] = torch.nn.Conv1d(
                    in_channels=args.hidden_dim,
                    out_channels=args.hidden_dim,
                    kernel_size=1,
                    bias=False)
                layer_list[name + 'norm{}'.format(l)] = torch.nn.BatchNorm1d(num_features=args.hidden_dim)
                layer_list[name + 'relu{}'.format(l)] = torch.nn.LeakyReLU()
            layer_list[name + 'conv_out'] = torch.nn.Conv1d(
                in_channels=args.hidden_dim,
                out_channels=1,
                kernel_size=1)
            
            return layer_list
        
        self.sim_network = torch.nn.Sequential(creat_network(self, 'sim_val'))
        mod_self = self
        mod_self.num_features_list = [args.hidden_dim]
        self.W_mean = torch.nn.Sequential(creat_network(mod_self, 'W_mean'))
        self.W_bias = torch.nn.Sequential(creat_network(mod_self, 'W_bias'))
        self.B_mean = torch.nn.Sequential(creat_network(mod_self, 'B_mean'))
        self.B_bias = torch.nn.Sequential(creat_network(mod_self, 'B_bias'))
        self.fc1 = torch.nn.Linear(args.hidden_dim, args.edge_num, bias=False)
        self.fc2 = torch.nn.Linear(args.hidden_dim, args.edge_num, bias=False)
        self.dropout = torch.nn.Dropout(args.dropout)
        self.eval_loss = torch.nn.KLDivLoss(reduction='batchmean')
        self.bn1 = BatchNorm1d(args.hidden_dim + args.input_dim)

    def forward(self, data):
        x, edge_index = data.x.to(self.device), data.BU_edge_index.to(self.device)
        x1 = copy.copy(x)
        x = self.conv1(x, edge_index)
        x2 = copy.copy(x)

        if self.args.edge_infer_bu:
            edge_loss, edge_pred = self.edge_infer(x, edge_index)
        else:
            edge_loss, edge_pred = None, None

        root_index = data.root_index
        root_features = torch.zeros(len(data.batch), x1.size(1)).to(self.device)
        batch_size = root_index.size(0)
        for batch_idx in range(batch_size):
            idxs = torch.eq(data.batch, batch_idx)
            root_features[idxs] = x1[root_index[batch_idx]]
        x = torch.cat([x, root_features], dim=1)

        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x, edge_index, edge_weight=edge_pred)
        x = F.relu(x)

        root_features = torch.zeros(len(data.batch), x2.size(1)).to(self.device)
        for batch_idx in range(batch_size):
            idxs = torch.eq(data.batch, batch_idx)
            root_features[idxs] = x2[root_index[batch_idx]]
        x = torch.cat([x, root_features], dim=1)
        x= scatter_mean(x, data.batch.to(self.device), dim=0)

        return x, edge_loss

    def edge_infer(self, x, edge_index):
        row, col = edge_index[0], edge_index[1]
        x_i = x[row - 1].unsqueeze(2)
        x_j = x[col - 1].unsqueeze(1)
        x_ij = torch.abs(x_i - x_j)
        sim_val = self.sim_network(x_ij)
        edge_pred = self.fc1(sim_val)
        edge_pred = torch.sigmoid(edge_pred)

        w_mean = self.W_mean(x_ij)
        w_bias = self.W_bias(x_ij)
        b_mean = self.B_mean(x_ij)
        b_bias = self.B_bias(x_ij)
        logit_mean = w_mean * sim_val + b_mean
        logit_var = torch.log((sim_val ** 2) * torch.exp(w_bias) + torch.exp(b_bias))

        edge_y = torch.normal(logit_mean, logit_var)
        edge_y = torch.sigmoid(edge_y)
        edge_y = self.fc2(edge_y)

        logp_x = F.log_softmax(edge_pred, dim=-1)
        p_y = F.softmax(edge_y, dim=-1)
        edge_loss = self.eval_loss(logp_x, p_y)
        return edge_loss, torch.mean(edge_pred, dim=-1).squeeze(1)


class EBGCN(torch.nn.Module):
    def __init__(self, args):
        super(EBGCN, self).__init__()
        self.args = args
        self.TDrumorGCN = TDrumorGCN(args)
        self.BUrumorGCN = BUrumorGCN(args)
        self.fc = torch.nn.Linear((args.hidden_dim + args.output_dim) * 2, args.num_labels)

    def forward(self, data):
        TD_x, TD_edge_loss = self.TDrumorGCN(data)
        BU_x, BU_edge_loss = self.BUrumorGCN(data)

        self.x = torch.cat([BU_x, TD_x], dim=1)
        out = self.fc(self.x)

        return out, TD_edge_loss, BU_edge_loss
