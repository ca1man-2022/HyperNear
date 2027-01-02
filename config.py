import argparse

# Settings of train_NIA.py (Tables 3-4): ED-HNN's train.py protocol and, for EDGNN,
# the per-dataset commands of its README. Features are row-normalised as in main.py.
# Command-line values take precedence.
TRANSFER = dict(split_scheme='random', add_self_loop=True, epochs=500, lr=0.001, wd=0.,
                dropout=0.5, input_drop=0.2)
_EDGNN = dict(All_num_layers=1, MLP_num_layers=0, MLP2_num_layers=0, MLP3_num_layers=1, aggregate='mean', restart_alpha=0.)
TRANSFER_MODELS = {
    'EDGNN': {
        ('cocitation', 'cora'): dict(_EDGNN, Classifier_num_layers=1, MLP_hidden=256, Classifier_hidden=256),
        ('cocitation', 'citeseer'): dict(_EDGNN, Classifier_num_layers=1, MLP_hidden=256, Classifier_hidden=256),
        ('cocitation', 'pubmed'): dict(All_num_layers=8, MLP_num_layers=2, MLP2_num_layers=2, MLP3_num_layers=2,
                                       Classifier_num_layers=2, MLP_hidden=512, Classifier_hidden=256,
                                       normalization='None', aggregate='mean', restart_alpha=0.5),
        ('coauthorship', 'cora'): dict(_EDGNN, Classifier_num_layers=2, MLP_hidden=128, Classifier_hidden=96),
        ('coauthorship', 'dblp'): dict(_EDGNN, Classifier_num_layers=2, MLP_hidden=128, Classifier_hidden=96)},
    'HyperGCN': dict(add_self_loop=False, lr=0.01, wd=5e-4),  # optimiser of UniGNN's HyperGCN
    # Widths and dropout below were chosen by validation accuracy.
    'HGNN': dict(HCHA_symdegnorm=True, MLP_hidden=256),
    'UniGCNII': dict(nhid=8, nhead=8, nlayer=2, lr=0.01),
}


def parse(argv=None, transfer=False):
    p = argparse.ArgumentParser("UniGNN: Unified Graph and Hypergraph Message Passing Model", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data', type=str, default='coauthorship', help='data name (coauthorship/cocitation)')
    p.add_argument('--dataset', type=str, default='cora', help='dataset name (e.g.: cora/dblp for coauthorship, cora/citeseer/pubmed for cocitation)')
    p.add_argument('--model-name', type=str, default=None, help='UniGNN Model(UniGCN, UniGAT, UniGIN, UniSAGE...)')
    p.add_argument('--first-aggregate', type=str, default='mean', help='aggregation for hyperedge h_e: max, sum, mean')
    p.add_argument('--second-aggregate', type=str, default='sum', help='aggregation for node x_i: max, sum, mean')
    p.add_argument('--add-self-loop', action=argparse.BooleanOptionalAction, default=False, help='add-self-loop to hypergraph')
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
    p.add_argument('--perturbation-std', type=float, default=0.5, help='std of the Gaussian perturbation in Eq. (11), on row-normalised features')
    p.add_argument('--nodes-per-hyperedge', type=int, default=1, help='m in Algorithm 1: injected nodes per selected hyperedge')
    p.add_argument('--injected-edge', choices=['paper','isolated'], default='paper',
                   help='paper: the injected hyperedge also holds the original nodes of the selected hyperedges (Eq. (4), Fig. 2); isolated: injected nodes only')
    p.add_argument('--budget', type=int, default=None, help='optional bound B on added incidences; default: no bound beyond k, ir and m')
    p.add_argument('--split-steps', type=int, default=None, help='maximum number of split proposals; default: one per injected node, at least 400')
    p.add_argument('--attack-labels', choices=['predicted','train'], default='predicted',
                   help='classification loss of Eq. (14): all original nodes, with the predictions of the local model where the training split gives no label, or training nodes only')
    p.add_argument('--split-patience', type=int, default=0, help='stop after this many consecutive rejected splits; 0 uses every proposal')
    p.add_argument('--dev-fold', type=int, default=0, choices=range(0, 6), help='1..5: train and evaluate inside the official training split only (parameter selection)')
    p.add_argument('--attack', choices=['hypernear','random','nda','fga'], default='hypernear', help='attack method (Sec. 5.1)')
    p.add_argument('--random-features', choices=['normalized','noise'], default='normalized',
                   help='Random baseline: uniform features scaled like a dataset row, or Gaussian with --perturbation-std')
    p.add_argument('--fga-level', choices=['entry','node'], default='entry',
                   help='FGA changes whole feature rows (node) or, as in Chen et al. (2018), one feature value per iteration (entry)')
    p.add_argument('--fga-steps', type=int, default=10, help='FGA iterations over which the perturbed nodes are spread (node level)')
    p.add_argument('--split-scheme', choices=['fixed','random'], default='fixed',
                   help='fixed: the ten train/test splits of the benchmark; random: train/validation/test by --train_prop and --valid_prop')
    p.add_argument('--train_prop', type=float, default=0.5)
    p.add_argument('--valid_prop', type=float, default=0.25)
    p.add_argument('--raw-features', action=argparse.BooleanOptionalAction, default=False, help='skip row normalisation of the features')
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
    if transfer:
        name = a.method or a.model_name or 'EDGNN'
        key = (('coauthorship', a.dname.split('_', 1)[1]) if a.dname.startswith('coauthor_') else ('cocitation', a.dname)) \
            if a.dname else (a.data, a.dataset)
        preset = TRANSFER_MODELS.get(name, {})
        p.set_defaults(**{**TRANSFER, **(preset.get(key, {}) if name == 'EDGNN' else preset)})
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
    if a.epochs < 1 or a.n_runs < 1 or a.split < 1 or (a.split_scheme == 'fixed' and a.split + a.n_runs > 11):
        p.error('epochs >= 1; fixed split numbers 1..10')
    if not (0 <= a.ir <= 1 and 0 <= a.k <= 100 and a.tau > 0 and a.perturbation_std >= 0 and a.nodes_per_hyperedge >= 1 and a.split_patience >= 0):
        p.error('invalid injection ratio, k percent, tau, perturbation std, nodes per hyperedge or patience')
    if a.fga_steps < 1 or not (0 < a.train_prop < 1 and 0 < a.valid_prop < 1 and a.train_prop + a.valid_prop < 1):
        p.error('fga steps >= 1; train_prop and valid_prop must leave a test set')
    if a.split_scheme == 'random' and a.dev_fold:
        p.error('--dev-fold applies to the fixed splits')
    if (a.split_steps is not None and a.split_steps < 0) or (a.budget is not None and a.budget < 0):
        p.error('split steps and budget must be nonnegative')
    if a.nlayer < 2 or a.All_num_layers < 1:
        p.error('require nlayer >= 2 and All_num_layers >= 1')
    return a
