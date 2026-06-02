import numpy as np

from typing import List, Tuple, Dict

import torch
from torch.nn import LazyLinear
from torch_geometric.nn import RGCNConv, GCNConv, GATConv, Linear
from torch_geometric.nn.aggr import AttentionalAggregation
from torch_geometric.data import Data, Batch
import torch.nn.functional as F
import torch.optim as optim

from utils import trunc_normal

from IPython.display import clear_output
import matplotlib.pyplot as plt

class ActorCriticRGCN:
    class Actor(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.edge_type = CktGraph.edge_type
            self.num_nodes = CktGraph.num_nodes
            self.num_relations = CktGraph.num_relations
    
            self.in_channels = self.num_node_features
            self.out_channels = self.action_dim
            self.conv1 = RGCNConv(self.in_channels, 32, self.num_relations,
                                  num_bases=32)
            self.conv2 = RGCNConv(32, 32, self.num_relations,
                                  num_bases=32)
            self.conv3 = RGCNConv(32, 16, self.num_relations,
                                  num_bases=32)
            self.conv4 = RGCNConv(16, 16, self.num_relations,
                                  num_bases=32)
            # Attention pooling: apprend quels transistors (nœuds) sont importants
            self.pool = AttentionalAggregation(gate_nn=torch.nn.Linear(16, 1))
            self.lin1 = LazyLinear(self.out_channels)

        def forward(self, state):
            if len(state.shape) == 2:  # if it is not batched graph data (only one data)
                state = state.reshape(1, state.shape[0], state.shape[1])

            batch_size = state.shape[0]
            device = self.device
            edge_type_batched = self.edge_type.repeat(batch_size)

            data_list = [Data(x=state[i], edge_index=self.edge_index) for i in range(batch_size)]
            batch_data = Batch.from_data_list(data_list).to(device)

            x = F.relu(self.conv1(batch_data.x, batch_data.edge_index, edge_type_batched))
            x = F.relu(self.conv2(x, batch_data.edge_index, edge_type_batched))
            x = F.relu(self.conv3(x, batch_data.edge_index, edge_type_batched))
            x = F.relu(self.conv4(x, batch_data.edge_index, edge_type_batched))
            x = self.pool(x, batch_data.batch)   # (batch_size, 16) — pondération apprise par nœud
            x = torch.tanh(self.lin1(x))

            return x


    class Critic(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.edge_type = CktGraph.edge_type
            self.num_nodes = CktGraph.num_nodes
            self.num_relations = CktGraph.num_relations

            self.in_channels = self.num_node_features + self.action_dim
            self.out_channels = 1
            self.conv1 = RGCNConv(self.in_channels, 32, self.num_relations,
                                  num_bases=32)
            self.conv2 = RGCNConv(32, 32, self.num_relations,
                                  num_bases=32)
            self.conv3 = RGCNConv(32, 16, self.num_relations,
                                  num_bases=32)
            self.conv4 = RGCNConv(16, 16, self.num_relations,
                                  num_bases=32)
            self.pool = AttentionalAggregation(gate_nn=torch.nn.Linear(16, 1))
            self.lin1 = LazyLinear(self.out_channels)

        def forward(self, state, action):
            batch_size = state.shape[0]
            device = self.device
            edge_type_batched = self.edge_type.repeat(batch_size)

            action = action.repeat_interleave(self.num_nodes, 0).reshape(
                batch_size, self.num_nodes, -1)
            node_features = torch.cat((state, action), axis=2)

            data_list = [Data(x=node_features[i], edge_index=self.edge_index) for i in range(batch_size)]
            batch_data = Batch.from_data_list(data_list).to(device)

            x = F.relu(self.conv1(batch_data.x, batch_data.edge_index, edge_type_batched))
            x = F.relu(self.conv2(x, batch_data.edge_index, edge_type_batched))
            x = F.relu(self.conv3(x, batch_data.edge_index, edge_type_batched))
            x = F.relu(self.conv4(x, batch_data.edge_index, edge_type_batched))
            x = self.pool(x, batch_data.batch)   # (batch_size, 16)

            return self.lin1(x)
        
class ActorCriticGCN:
    class Actor(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes
    
            self.in_channels = self.num_node_features
            self.out_channels = self.action_dim
            self.conv1 = GCNConv(self.in_channels, 32)
            self.conv2 = GCNConv(32, 32)
            self.conv3 = GCNConv(32, 16)
            self.conv4 = GCNConv(16, 16)
            self.lin1 = LazyLinear(self.out_channels)
    
        def forward(self, state):
            if len(state.shape) == 2:
                state = state.reshape(1, state.shape[0], state.shape[1])

            batch_size = state.shape[0]
            device = self.device

            data_list = [Data(x=state[i], edge_index=self.edge_index) for i in range(batch_size)]
            batch_data = Batch.from_data_list(data_list).to(device)

            x = F.relu(self.conv1(batch_data.x, batch_data.edge_index))
            x = F.relu(self.conv2(x, batch_data.edge_index))
            x = F.relu(self.conv3(x, batch_data.edge_index))
            x = F.relu(self.conv4(x, batch_data.edge_index))

            return torch.tanh(self.lin1(x.reshape(batch_size, -1)))

    class Critic(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes

            self.in_channels = self.num_node_features + self.action_dim
            self.out_channels = 1
            self.conv1 = GCNConv(self.in_channels, 32)
            self.conv2 = GCNConv(32, 32)
            self.conv3 = GCNConv(32, 16)
            self.conv4 = GCNConv(16, 16)
            self.lin1 = LazyLinear(self.out_channels)

        def forward(self, state, action):
            batch_size = state.shape[0]
            device = self.device

            action = action.repeat_interleave(self.num_nodes, 0).reshape(
                batch_size, self.num_nodes, -1)
            node_features = torch.cat((state, action), axis=2)

            data_list = [Data(x=node_features[i], edge_index=self.edge_index) for i in range(batch_size)]
            batch_data = Batch.from_data_list(data_list).to(device)

            x = F.relu(self.conv1(batch_data.x, batch_data.edge_index))
            x = F.relu(self.conv2(x, batch_data.edge_index))
            x = F.relu(self.conv3(x, batch_data.edge_index))
            x = F.relu(self.conv4(x, batch_data.edge_index))

            return self.lin1(x.reshape(batch_size, -1))

class ActorCriticGAT:
    class Actor(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes
    
            self.in_channels = self.num_node_features
            self.out_channels = self.action_dim
            self.conv1 = GATConv(self.in_channels, 32)
            self.conv2 = GATConv(32, 32)
            self.conv3 = GATConv(32, 16)
            self.conv4 = GATConv(16, 16)
            self.lin1 = LazyLinear(self.out_channels)
    
        def forward(self, state):
            if len(state.shape) == 2:
                state = state.reshape(1, state.shape[0], state.shape[1])

            batch_size = state.shape[0]
            device = self.device

            data_list = [Data(x=state[i], edge_index=self.edge_index) for i in range(batch_size)]
            batch_data = Batch.from_data_list(data_list).to(device)

            x = F.relu(self.conv1(batch_data.x, batch_data.edge_index))
            x = F.relu(self.conv2(x, batch_data.edge_index))
            x = F.relu(self.conv3(x, batch_data.edge_index))
            x = F.relu(self.conv4(x, batch_data.edge_index))

            return torch.tanh(self.lin1(x.reshape(batch_size, -1)))

    class Critic(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes

            self.in_channels = self.num_node_features + self.action_dim
            self.out_channels = 1
            self.conv1 = GATConv(self.in_channels, 32)
            self.conv2 = GATConv(32, 32)
            self.conv3 = GATConv(32, 16)
            self.conv4 = GATConv(16, 16)
            self.lin1 = LazyLinear(self.out_channels)

        def forward(self, state, action):
            batch_size = state.shape[0]
            device = self.device

            action = action.repeat_interleave(self.num_nodes, 0).reshape(
                batch_size, self.num_nodes, -1)
            node_features = torch.cat((state, action), axis=2)

            data_list = [Data(x=node_features[i], edge_index=self.edge_index) for i in range(batch_size)]
            batch_data = Batch.from_data_list(data_list).to(device)

            x = F.relu(self.conv1(batch_data.x, batch_data.edge_index))
            x = F.relu(self.conv2(x, batch_data.edge_index))
            x = F.relu(self.conv3(x, batch_data.edge_index))
            x = F.relu(self.conv4(x, batch_data.edge_index))

            return self.lin1(x.reshape(batch_size, -1))

class ActorCriticMLP:
    class Actor(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes
    
            self.in_channels = self.num_node_features
            self.out_channels = self.action_dim
            self.mlp1 = Linear(self.in_channels, 32)
            self.mlp2 = Linear(32, 32)
            self.mlp3 = Linear(32, 16)
            self.mlp4 = Linear(16, 16)
            self.lin1 = LazyLinear(self.out_channels)
    
        def forward(self, state):
            if len(state.shape) == 2:
                state = state.reshape(1, state.shape[0], state.shape[1])

            batch_size = state.shape[0]

            x = F.relu(self.mlp1(state))   # (batch, nodes, 32)
            x = F.relu(self.mlp2(x))
            x = F.relu(self.mlp3(x))
            x = F.relu(self.mlp4(x))       # (batch, nodes, 16)

            return torch.tanh(self.lin1(x.reshape(batch_size, -1)))

    class Critic(torch.nn.Module):
        def __init__(self, CktGraph):
            super().__init__()
            self.num_node_features = CktGraph.num_node_features
            self.action_dim = CktGraph.action_dim
            self.device = CktGraph.device
            self.edge_index = CktGraph.edge_index
            self.num_nodes = CktGraph.num_nodes

            self.in_channels = self.num_node_features + self.action_dim
            self.out_channels = 1
            self.mlp1 = Linear(self.in_channels, 32)
            self.mlp2 = Linear(32, 32)
            self.mlp3 = Linear(32, 16)
            self.mlp4 = Linear(16, 16)
            self.lin1 = LazyLinear(self.out_channels)

        def forward(self, state, action):
            batch_size = state.shape[0]

            action = action.repeat_interleave(self.num_nodes, 0).reshape(
                batch_size, self.num_nodes, -1)
            node_features = torch.cat((state, action), axis=2)  # (batch, nodes, feats+action)

            x = F.relu(self.mlp1(node_features))
            x = F.relu(self.mlp2(x))
            x = F.relu(self.mlp3(x))
            x = F.relu(self.mlp4(x))

            return self.lin1(x.reshape(batch_size, -1))
