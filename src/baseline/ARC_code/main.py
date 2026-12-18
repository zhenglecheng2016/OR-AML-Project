import argparse
from utils import *
import warnings
from train_test import ARCDetector
import numpy as np
import time
import pandas as pd


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser()
parser.add_argument('--trials', type=int, default=1)
parser.add_argument('--model', type=str, default='ARC')
parser.add_argument('--shot', type=int, default=10)
parser.add_argument('--json_dir', type=str, default='./best_param_pt')
args = parser.parse_known_args()[0]

dataset_path = "../../dataset/large_dataset_no_distribution_shift/"
graph_name = ['US bank', 'Germany Bank', 'France Bank', 'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries']
# graph_name = ['Rest_countries']
graphs = [Dataset(name, prefix=dataset_path) for name in graph_name]

# datasets_test = ['cora', 'Flickr', 'ACM', 'BlogCatalog', 'Facebook', 'weibo', 'Reddit', 'Amazon']
# # datasets_train = ['pubmed', 'citeseer', 'questions', 'YelpChi']
# datasets_train = ['ACM']

data_test = graphs
data_train = graphs


model = args.model
model_result = {'name': model}
# print('Training on {} datasets:'.format(len(datasets_train)), datasets_train)
# print('Test on {} datasets:'.format(len(datasets_test)), datasets_test)

train_config = {
    'device': 'cuda',
    'epochs': 500,
    'metric': 'AUPRC',
    'testdsets': graphs,
}
dims = 8
# data_train = [Dataset(dims, name) for name in datasets_train]
# data_test = [Dataset(dims, name) for name in datasets_test]  # CPU
model_config = read_json(model, args.shot, args.json_dir)

if model_config is None:
    model_config = {'model': model, 'lr': 1e-4, 'drop_rate': 0., 'h_feats': 1024, 'topk': 10,
                    'weight_decay': 5e-5, 'in_feats': dims, 'num_hops': 3}
    print('use default model config')
else:
    print('use saved best model config')
    print(model_config)
start_time = time.time()
for tr_data in data_train:
    tr_data.propagated(model_config['num_hops'])
for te_data in data_test:
    te_data.propagated(model_config['num_hops'])

model_config['model'] = model
model_config['in_feats'] = dims
# Initialize dictionaries to store scores for each test dataset
for t in range(args.trials):
    print("Model {}, Trial {}".format(model, t))
    set_seed(t)
    train_config['seed'] = t
    data = {'train': data_train, 'test': data_test}
    detector = ARCDetector(train_config, model_config, data)
    results = detector.train()
    pd.DataFrame(results).to_csv("arc_evaluation_results.csv", index=False)

