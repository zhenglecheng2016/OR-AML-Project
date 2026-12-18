import os.path
from utils import *
from model import Model
import argparse
import time
from sklearn.metrics import roc_auc_score, average_precision_score, auc, precision_recall_curve, confusion_matrix
import torch
import pandas as pd


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

def main(args, graph):
    set_seed(args.seed)

    # seed =args.seed
    # np.random.seed(seed)
    # torch.manual_seed(seed)
    # Load and preprocess data
    config = dict()
    config['beta'] = 0
    config['norm'] = True
    config['clusters'] = args.clusters
    config['cutting'] = 3
    config['lamb'] = 1
    config['alpha'] = 0.8
    config['norm'] = False

    # raw_features, features, adj1, adj2, ano_label, raw_adj1, raw_adj2, config, idx_train, idx_val, idx_test, all_edges = load_dataset(args)
    # raw_features, features, adj1, adj2, ano_label, raw_adj1, raw_adj2, config, idx_train, idx_val, idx_test, all_edges = load_dataset(args)
    # adjacency_matrix = torch.zeros(graph.x.shape[0],graph.x.shape[0])
    raw_features = graph.x
    edge_index = graph.edge_idx.T  # [2, E]
    num_nodes = graph.x.shape[0]
    config['ft_size'] = raw_features.shape[1]
    values = torch.ones(edge_index.size(1), device=edge_index.device)

    adj_sparse = torch.sparse_coo_tensor(
        edge_index,
        values,
        size=(num_nodes, num_nodes)
    ).to_dense()

    features = graph.x
    adj1 = adj_sparse
    adj2 = adj_sparse
    raw_adj1 = adj1
    raw_adj2 = adj2
    ano_label = graph.label.cpu().numpy()
    idx_train = graph.train_idx
    # idx_val = graph.train_idx.cuda()
    idx_test = graph.test_idx
    # all_edges = graph.edge_idx


    pos_indices = list(set(np.where(ano_label == 1)[0].tolist()).intersection(idx_train))
    neg_indices = list(set(np.where(ano_label == 0)[0].tolist()).intersection(idx_train))
    # Initialize model and optimizer
    optimiser_list = []
    model_list = []
    for i in range(args.cutting):
        model = Model(config['ft_size'], args.embedding_dim, 'prelu', args.readout, config)
        optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        if torch.cuda.is_available():
            model = model.cuda()
            optimiser_list.append(optimiser)
            model_list.append(model)

    if torch.cuda.is_available():
        print('Using CUDA')
        features = features.cuda()
        raw_features = raw_features.cuda()
        raw_adj1 = raw_adj1.cuda()
        if raw_adj2 is not None:
            raw_adj2 = raw_adj2.cuda()

    start = time.time()
    # Train model
    total_epoch = args.num_epoch * config['cutting']
    new_adj_list1 = []
    new_adj_list2 = []
    new_adj_list1.append(raw_adj1)
    all_cut_adj1 = torch.cat(new_adj_list1)
    if os.path.exists('./data/{}_distance1.npy'.format(args.dataset)):
        dis_array1 = torch.FloatTensor(np.load('./data/{}_distance1.npy'.format(args.dataset)))
    else:
        dis_array1 = calc_distance(raw_adj1[:, :], raw_features[:, :])
        np.save('./data/{}_distance1.npy'.format(args.dataset), dis_array1.cpu().numpy())
    if raw_adj2 is not None:
        new_adj_list2.append(raw_adj2)
        all_cut_adj2 = torch.cat(new_adj_list2)
        if os.path.exists('./data/{}_distance2.npy'.format(args.dataset)):
            dis_array2 = torch.FloatTensor(np.load('./data/{}_distance2.npy'.format(args.dataset)))
        else:
            dis_array2 = calc_distance(raw_adj1[:, :], raw_features[:, :])
            np.save('./data/{}_distance2.npy'.format(args.dataset), dis_array2.cpu().numpy())
    index = 0
    message_mean_list = []
    best_val_auc = 0
    for n_cut in range(config['cutting']):
        message_list = []
        optimiser_list[index].zero_grad()
        model_list[index].train()
        if torch.cuda.is_available():
            dis_array1 = dis_array1.cuda()
        cut_adj1 = graph_nsgt(dis_array1, all_cut_adj1[0, :, :])
        dis_array1 = dis_array1.cpu()
        cut_adj1 = cut_adj1.unsqueeze(0)
        adj_norm1 = normalize_adj_tensor(cut_adj1, args.dataset)
        if raw_adj2 is not None:
            if torch.cuda.is_available():
                dis_array2 = dis_array2.cuda()
            cut_adj2 = graph_nsgt(dis_array2, all_cut_adj2[0, :, :])
            dis_array2 = dis_array2.cpu()
            cut_adj2 = cut_adj2.unsqueeze(0)
            adj_norm2 = normalize_adj_tensor(cut_adj2)
        else:
            adj_norm2 = None
        y_true = torch.Tensor(ano_label[idx_train]).cuda()

        for epoch in range(args.num_epoch):
            node_emb, cluster_sim, loss, prediction = model_list[index].forward(features[0], adj_norm1, raw_adj1, adj_norm2, all_edges, pos_indices=pos_indices, neg_indices=neg_indices)
            fn = torch.nn.BCEWithLogitsLoss()
            # loss += fn(prediction[idx_train], y_true) * 100000
            loss = fn(prediction[idx_train], y_true)
            loss.backward()
            optimiser_list[index].step()
            loss = loss.detach().cpu().numpy()
            if (epoch + 1) % 100 == 0:
                print('Epoch [{}/{}], time: {:.4f}, Loss: {:.4f}'.format(n_cut * args.num_epoch + epoch + 1,
                                                                         total_epoch, time.time() - start, loss))
        if (epoch + 1)% 100 == 0:
            y_true_test = torch.Tensor(ano_label[idx_test])
            prediction_test = prediction[idx_test].cpu().detach().numpy()
            auc_roc, auc_pr, ap = aucPerformance(y_true_test, prediction_test)
            print("Test, AUC-ROC %.4f, AUC-PR %.4f, AP %.4f" % (auc_roc, auc_pr, ap))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_res = evaluate_model_on_loader(model_list[index], graph, device=device)
    print(
        f"[Global model] Eval on client {i} | ROC={eval_res['roc']:.4f} AP={eval_res['ap']:.4f} Type1={eval_res['type1']:.4f} Type2={eval_res['type2']:.4f}")
    return eval_res


def evaluate_model_on_loader(model, data_loader, device='cpu'):
    model.eval()
    ys, yps = [], []
    with torch.no_grad():
        for Xb, yb in data_loader:
            Xb = Xb.to(device)
            yp = model(Xb).cpu().numpy()
            ys.append(yb.numpy())
            yps.append(yp)
    y_tr = np.vstack(ys).ravel()
    y_p = np.vstack(yps).ravel()
    roc = roc_auc_score(y_tr, y_p) if len(np.unique(y_tr)) > 1 else float('nan')
    ap = average_precision_score(y_tr, y_p) if len(np.unique(y_tr)) > 1 else float('nan')
    type1, type2 = compute_type_errors(y_tr, y_p, threshold=0.5)
    return {'roc': roc, 'ap': ap, 'type1': type1, 'type2': type2, 'y_true': y_tr, 'y_score': y_p}


def compute_type_errors(y_true, y_score, threshold=0.5, EPS=1e-8):
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    type1_error = fp / (fp + tn + EPS)
    type2_error = fn / (fn + tp + EPS)
    return type1_error, type2_error


def aucPerformance(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    roc_auc = roc_auc_score(y_true, y_pred)
    precision, recall, _ = precision_recall_curve(y_true, y_pred)
    auc_pr = auc(recall, precision)
    ap = average_precision_score(y_true, y_pred)
    return roc_auc, auc_pr, ap


if __name__ == '__main__':
    # Set argument
    parser = argparse.ArgumentParser(description='Cluster-Aware Graph Anomaly Detection (CARE-demo)')
    parser.add_argument('--dataset', type=str, default='Amazon', help='Amazon | BlogCatalog | imdb | dblp')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--embedding_dim', type=int, default=128)
    parser.add_argument('--num_epoch', type=int, default=2500)
    parser.add_argument('--readout', type=str, default='avg')  # max min avg  weighted_sum
    parser.add_argument('--cutting', type=int, default=25)  # 7, 15, 25
    parser.add_argument('--lamb', type=float, default=0.1)  # 0  0.5  1
    parser.add_argument('--alpha', type=float, default=0.8)  # 0  0.5  1
    parser.add_argument('--clusters', type=int, default=10)  # 0  0.5  1
    args = parser.parse_args()
    print('Dataset: ', args.dataset)
    dataset_path = "../../dataset/large_dataset_no_distribution_shift/"
    # graph_name = ['US bank', 'Germany Bank', 'France Bank', 'Italy Bank', 'Spain Bank', 'China Bank', 'Rest_countries']
    graph_name = ['Rest_countries']
    graphs = [Dataset(name, prefix=dataset_path) for name in graph_name]
    results = []
    for graph in graphs:
        print('\nGraph: ', graph.name)
        eval_res = main(args, graph)
        results.append({"GraphName": graph.name, "AUC": eval_res['roc'], "AP": eval_res['ap'],
                        "Type1": eval_res['type1'], "Type2": eval_res['type2']})
        # print(results_meta_gdn)
        print("Average Testing performance of GDN: AUC-ROC: {:.4f},  AUC-PR: {:.4f} , Type I Error: {:.4f} , Type II Error: {:.4f} ".format(
            eval_res['roc'], eval_res['ap'], eval_res['type1'], eval_res['type2']))
    pd.DataFrame(results).to_csv("gnn_evaluation_results.csv", index=False)

