import argparse


def parse(argv=None, transfer=False):
    p = argparse.ArgumentParser("UniGNN: Unified Graph and Hypergraph Message Passing Model", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data', type=str, default='coauthorship', help='data name (coauthorship/cocitation)')
    p.add_argument('--dataset', type=str, default='cora', help='dataset name (e.g.: cora/dblp for coauthorship, cora/citeseer/pubmed for cocitation)')
    p.add_argument('--model-name', type=str, default=None, help='UniGNN Model(UniGCN, UniGAT, UniGIN, UniSAGE...)')
    p.add_argument('--first-aggregate', type=str, default='mean', help='aggregation for hyperedge h_e: max, sum, mean')
    p.add_argument('--second-aggregate', type=str, default='sum', help='aggregation for node x_i: max, sum, mean')
    p.add_argument('--add-self-loop', action="store_true", help='add-self-loop to hypergraph')
    p.add_argument('--use-norm', action="store_true", help='use norm in the final layer')
    p.add_argument('--activation', type=str, default='relu', help='activation layer between UniConvs')
    p.add_argument('--nlayer', type=int, default=2, help='number of hidden layers')
    p.add_argument('--nhid', type=int, default=8, help='number of hidden features, note that actually it\'s #nhid x #nhead')
    p.add_argument('--nhead', type=int, default=8, help='number of conv heads')
    p.add_argument('--dropout', type=float, default=0.6, help='dropout probability after UniConv layer')
    p.add_argument('--input-drop', type=float, default=0.6, help='dropout probability for input layer')
    p.add_argument('--attn-drop', type=float, default=0.6, help='dropout probability for attentions in UniGATConv')
    p.add_argument('--lr', type=float, default=0.01, help='learning rate')
    p.add_argument('--wd', type=float, default=5e-4, help='weight decay')
    p.add_argument('--epochs', type=int, default=200, help='number of epochs to train')
    p.add_argument('--n-runs', type=int, default=None, help='number of runs for repeated experiments')
    p.add_argument('--gpu', type=int, default=0, help='gpu id to use')
    p.add_argument('--seed', type=int, default=4202, help='seed for randomness')
    p.add_argument('--patience', type=int, default=200, help='early stop after specific epochs')
    p.add_argument('--nostdout', action="store_true",  help='do not output logging to terminal')
    p.add_argument('--split', type=int, default=1,  help='choose which train/test split to use')
    p.add_argument('--out-dir', type=str, default='runs/test',  help='output dir')
    p.add_argument('--lambda_h', type=float, default=0.1, help="Homophily weight parameter")
    p.add_argument('--k', type=int, default=10, help="Ratio of injected hyperedges")
    p.add_argument('--ir', type=float, default=0.05, help="Ratio of injected nodes")
    p.add_argument('--method', choices=['UniGCN','UniGAT','UniGIN','UniSAGE','UniGCNII','HGNN','HyperGCN','EDGNN'])
    p.add_argument('--dname', choices=['coauthor_cora','coauthor_dblp','cora','citeseer','pubmed'])
    p.add_argument('--runs', type=int, help='legacy alias for --n-runs')
    p.add_argument('--data-root', default='datasets')
    p.add_argument('--device', choices=['cpu','cuda'], default=None)
    p.add_argument('--tau', type=float, default=0.1)
    p.add_argument('--perturbation-std', type=float, default=0.01)
    p.add_argument('--budget', type=int, default=None, help='optional maximum added incidences; default 2*floor(N*ir)')
    p.add_argument('--split-steps', type=int, default=None, help='maximum number of structural proposals; defaults to epochs')
    p.add_argument('--protocol', choices=['fixed','poisoning'], default='fixed',
                   help='fixed pretrained model (default) or additional fresh fit on frozen augmented graph')
    p.add_argument('--All_num_layers', type=int, default=2)
    p.add_argument('--MLP_num_layers', type=int, default=2)
    p.add_argument('--MLP2_num_layers', type=int, default=-1)
    p.add_argument('--MLP3_num_layers', type=int, default=-1)
    p.add_argument('--Classifier_num_layers', type=int, default=2)
    p.add_argument('--MLP_hidden', type=int, default=64)
    p.add_argument('--Classifier_hidden', type=int, default=64)
    p.add_argument('--aggregate', choices=['mean','sum'], default='mean')
    p.add_argument('--restart_alpha', type=float, default=0.5)
    p.add_argument('--normalization', choices=['ln','bn','None'], default='ln')
    p.add_argument('--edconv_type', choices=['EquivSet','JumpLink','MeanDeg'], default='EquivSet')
    p.add_argument('--HCHA_symdegnorm', action='store_true', help='HGNN uses symmetric normalization')
    p.set_defaults(AllSet_input_norm=True)
    a = p.parse_args(argv)
    if a.method and a.model_name and a.method != a.model_name:
        p.error('--method and --model-name disagree')
    a.model_name = a.method or a.model_name or ('EDGNN' if transfer else 'UniSAGE')
    if a.model_name not in ('UniGCN','UniGAT','UniGIN','UniSAGE','UniGCNII','HyperGCN','HGNN','EDGNN'):
        p.error(f'unknown model {a.model_name}')
    if a.dname:
        a.data, a.dataset = ('coauthorship', a.dname.split('_',1)[1]) if a.dname.startswith('coauthor_') else ('cocitation', a.dname)
    a.n_runs = a.n_runs if a.n_runs is not None else (a.runs if a.runs is not None else 10)
    if a.runs is not None and a.runs != a.n_runs:
        print('Note: --n-runs takes precedence over legacy --runs.')
    if a.epochs < 1 or a.n_runs < 1 or a.split < 1 or a.split + a.n_runs > 11:
        p.error('epochs >= 1; fixed split numbers 1..10')
    if not (0 <= a.ir <= 1 and 0 <= a.k <= 100 and a.tau > 0 and a.lambda_h >= 0 and a.perturbation_std >= 0):
        p.error('invalid injection ratio, k percent, tau, lambda_h or perturbation std')
    if a.split_steps is None:
        a.split_steps = a.epochs
    if a.split_steps < 0 or (a.budget is not None and a.budget < 0):
        p.error('split steps and budget must be nonnegative')
    if a.nlayer < 2 or a.All_num_layers < 1:
        p.error('require nlayer >= 2 and All_num_layers >= 1')
    return a
