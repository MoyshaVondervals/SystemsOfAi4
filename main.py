# -*- coding: utf-8 -*-
import os
import glob
import re
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


OUTPUT_DIR = "knn_results"
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
RANDOM_SEED = 42
RANDOM_FEATURE_COUNT = 6
FIXED_FEATURES_DEFAULT = ['Alcohol', 'Malic Acid', 'Ash', 'Magnesium', 'Proline', 'Color intensity']
KS_TO_EVALUATE = [3, 5, 10]
TEST_SIZE = 0.3
PERCENTILES = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]

np.random.seed(RANDOM_SEED)
os.makedirs(PLOT_DIR, exist_ok=True)

def sanitize_filename(name, maxlen=200):
    return re.sub(r'[^0-9A-Za-z_\-\.]', '_', str(name))[:maxlen]

def find_csv_file():
    csvs = glob.glob("*.csv")
    if not csvs:
        raise FileNotFoundError("CSV не найден в текущей директории.")
    if len(csvs) == 1:
        return csvs[0]
    lower = [f.lower() for f in csvs]
    candidates = [csvs[i] for i,s in enumerate(lower) if ('wine' in s or 'data' in s or 'dataset' in s)]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        return max(candidates, key=os.path.getsize)
    return max(csvs, key=os.path.getsize)

csv_path = find_csv_file()

def load_csv_smart(path):
    for sep in [',',';','\t']:
        try:
            return pd.read_csv(path, sep=sep)
        except Exception:
            pass
    return pd.read_csv(path, engine='python')

df = load_csv_smart(csv_path)

def detect_target_column(df):
    lowers = {c: c.lower() for c in df.columns}
    for name in ('target','label','y','wine','class','classes'):
        for c,lc in lowers.items():
            if lc == name:
                return c
    for c in reversed(df.columns):
        if df[c].nunique(dropna=True) <= 20:
            return c
    return df.columns[-1]

target_col = detect_target_column(df)

df.columns = [str(c).strip() for c in df.columns]
feature_cols = [c for c in df.columns if c != target_col]
df_proc = df.copy()

num_cols = df_proc[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in feature_cols if c not in num_cols]

for c in num_cols:
    if df_proc[c].isna().sum():
        df_proc[c] = df_proc[c].fillna(df_proc[c].mean())

for c in cat_cols:
    if df_proc[c].isna().sum():
        m = df_proc[c].mode(dropna=True)
        df_proc[c] = df_proc[c].fillna(m[0] if len(m)>0 else "")

MAX_ONE_HOT = 30
encoded_df = pd.DataFrame(index=df_proc.index)
for c in feature_cols:
    if c in num_cols:
        encoded_df[c] = df_proc[c].astype(float)
    else:
        nun = df_proc[c].nunique(dropna=True)
        if nun <= MAX_ONE_HOT:
            d = pd.get_dummies(df_proc[c].astype(str), prefix=sanitize_filename(c))
            encoded_df = pd.concat([encoded_df, d], axis=1)
        else:
            encoded_df[c] = pd.factorize(df_proc[c].astype(str))[0].astype(float)

if df_proc[target_col].dtype.kind in 'iufc':
    y = df_proc[target_col].values
else:
    y, uniques = pd.factorize(df_proc[target_col].astype(str))

X_df = encoded_df.copy()

means = X_df.mean()
stds = X_df.std(ddof=0).replace(0, 1.0)
X_scaled = (X_df - means) / stds

stats_table = pd.DataFrame(index=X_df.columns)
stats_table['count'] = X_df.count()
stats_table['mean']  = X_df.mean()
stats_table['std']   = X_df.std(ddof=0)
stats_table['min']   = X_df.min()
for p in PERCENTILES:
    stats_table[f'{int(p*100)}%'] = X_df.quantile(p)
stats_table['max']   = X_df.max()

os.makedirs(OUTPUT_DIR, exist_ok=True)
stats_table.to_csv(os.path.join(OUTPUT_DIR, 'statistics_table.csv'))

def save_histograms_grid(X_df, out_dir):
    n = len(X_df.columns)
    ncols = 3
    nrows = math.ceil(n/ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 3*nrows), dpi=150)
    axes = axes.flatten()
    for i,col in enumerate(X_df.columns):
        ax = axes[i]
        ax.hist(X_df[col].values, bins=30)
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel('Count')
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    p = os.path.join(out_dir, sanitize_filename('histograms_all_features') + '.png')
    plt.savefig(p, bbox_inches='tight')
    plt.close()

def save_boxplot_all(X_df, out_dir):
    fig, ax = plt.subplots(figsize=(12, max(6, 0.25*len(X_df.columns))), dpi=150)
    ax.boxplot([X_df[c].values for c in X_df.columns], tick_labels=X_df.columns, vert=False)
    ax.set_title("Boxplot всех признаков")
    p = os.path.join(out_dir, sanitize_filename('boxplot_all_features') + '.png')
    plt.savefig(p, bbox_inches='tight')
    plt.close()

def save_hist_plus_box_per_feature(X_df, out_dir):
    for col in X_df.columns:
        vals = X_df[col].values.astype(float)
        fig = plt.figure(figsize=(9, 3.2), dpi=200)
        gs = fig.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.25)
        ax1 = fig.add_subplot(gs[0,0])
        ax2 = fig.add_subplot(gs[0,1])
        ax1.hist(vals, bins=30, alpha=0.8)
        ax1.set_title(f'Распределение: {col}')
        ax1.set_xlabel(col)
        ax1.set_ylabel('Count')
        ax2.boxplot(vals, vert=True, widths=0.6, patch_artist=True)
        ax2.set_title('Boxplot')
        ax2.set_xticks([])
        ax2.set_ylabel(col)
        ax2.set_ylim(min(vals) - 0.05*(abs(min(vals))+1e-9), max(vals) + 0.05*(abs(max(vals))+1e-9))
        fname = 'dist_box_' + sanitize_filename(col) + '.png'
        p = os.path.join(out_dir, fname)
        plt.savefig(p, bbox_inches='tight')
        plt.close()

def save_correlation_heatmap(X_df, out_dir):
    if X_df.shape[1] < 2:
        print("Недостаточно признаков для корреляции.")
        return
    corr = X_df.corr()
    n = corr.shape[0]
    fig_w = max(10, 0.9 * n)
    fig_h = max(8, 0.9 * n)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    im = ax.imshow(corr.values, cmap='viridis', vmin=-1, vmax=1)
    ax.set_xticks(np.arange(n)); ax.set_yticks(np.arange(n))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=10)
    ax.set_yticklabels(corr.index, fontsize=10)
    for (i, j), val in np.ndenumerate(corr.values):
        ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                color='white' if abs(val) > 0.55 else 'black', fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel('corr', rotation=90, va='center')
    p = os.path.join(out_dir, sanitize_filename('correlation_heatmap_large') + '.png')
    plt.savefig(p, bbox_inches='tight')
    plt.close()

save_histograms_grid(X_df, PLOT_DIR)
save_boxplot_all(X_df, PLOT_DIR)
save_hist_plus_box_per_feature(X_df, PLOT_DIR)
save_correlation_heatmap(X_df, PLOT_DIR)

preferred = ['Alcohol', 'Malic Acid', 'Color intensity']
num_cols_all = X_df.select_dtypes(include=[np.number]).columns.tolist()
three = [c for c in preferred if c in num_cols_all]
for c in num_cols_all:
    if len(three) >= 3: break
    if c not in three: three.append(c)
three = three[:3]
if len(three) == 3:
    fig = plt.figure(figsize=(8,6), dpi=150)
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X_df[three[0]].values, X_df[three[1]].values, X_df[three[2]].values, c=y, depthshade=True)
    ax.set_xlabel(three[0]); ax.set_ylabel(three[1]); ax.set_zlabel(three[2])
    p = os.path.join(PLOT_DIR, sanitize_filename('3d_scatter') + '.png')
    plt.savefig(p, bbox_inches='tight')
    plt.close()

class KNNFromScratch:
    def __init__(self):
        self.X_train = None; self.y_train = None
    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y); return self
    def _pairwise(self, X):
        X = np.asarray(X, dtype=float)
        A = np.sum(X**2, axis=1).reshape(-1,1)
        B = np.sum(self.X_train**2, axis=1).reshape(1,-1)
        cross = X.dot(self.X_train.T)
        d2 = np.maximum(A + B - 2*cross, 0.0)
        return np.sqrt(d2)
    def predict(self, X, k=3):
        d = self._pairwise(X)
        m = d.shape[0]; preds = np.zeros(m, dtype=self.y_train.dtype)
        for i in range(m):
            idx = np.argsort(d[i])[:k]
            neigh = self.y_train[idx]
            vals, counts = np.unique(neigh, return_counts=True)
            preds[i] = vals[counts == counts.max()].min()
        return preds

def stratified_train_test_split(X, y, test_size=0.3, random_state=None):
    rng = np.random.RandomState(random_state) if random_state is not None else np.random
    unique = np.unique(y); train_idx=[]; test_idx=[]
    for u in unique:
        idx = np.where(y==u)[0]; rng.shuffle(idx)
        n_test = max(1, int(round(len(idx)*test_size)))
        test_idx.extend(idx[:n_test].tolist()); train_idx.extend(idx[n_test:].tolist())
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

def print_split_summary(y_train, y_test, label="GLOBAL"):
    y_train = np.asarray(y_train)
    y_test  = np.asarray(y_test)
    classes = np.unique(np.concatenate([y_train, y_test]))
    n_tr, n_te = len(y_train), len(y_test)
    print(f"[{label}] Разбиение: train={n_tr}, test={n_te}, всего={n_tr + n_te}")
    for c in classes:
        ct_tr = int((y_train == c).sum())
        ct_te = int((y_test  == c).sum())
        tot   = ct_tr + ct_te
        p_tr  = ct_tr / tot if tot else 0.0
        p_te  = ct_te / tot if tot else 0.0
        print(f"  класс {c}: train={ct_tr} ({p_tr:.3f}), test={ct_te} ({p_te:.3f}), всего={tot}")
    print("-" * 60)

X_all = X_scaled.values; y_all = np.asarray(y)
X_tr, X_te, y_tr, y_te = stratified_train_test_split(X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_SEED)
print_split_summary(y_tr, y_te, label="базовый сплит")

all_feature_names = X_df.columns.tolist()
rng = np.random.RandomState(RANDOM_SEED)
random_features = all_feature_names if len(all_feature_names) <= RANDOM_FEATURE_COUNT else list(rng.choice(all_feature_names, size=RANDOM_FEATURE_COUNT, replace=False))
fixed_features = [f for f in FIXED_FEATURES_DEFAULT if f in all_feature_names]
if len(fixed_features) < len(FIXED_FEATURES_DEFAULT):
    for f in all_feature_names:
        if f not in fixed_features:
            fixed_features.append(f)
        if len(fixed_features) >= len(FIXED_FEATURES_DEFAULT): break

print("Random features:", random_features)
print("Fixed features:", fixed_features)

def confusion_and_report(y_true, y_pred):
    classes = np.unique(np.concatenate([y_true, y_pred]))
    idx = {c:i for i,c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t,p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    acc = np.trace(cm)/cm.sum() if cm.sum()>0 else 0.0
    prec=[]; rec=[]; f1=[]; sup=[]
    for i in range(len(classes)):
        tp = cm[i,i]; fp = cm[:,i].sum()-tp; fn = cm[i,:].sum()-tp
        p = tp/(tp+fp) if (tp+fp)>0 else 0.0
        r = tp/(tp+fn) if (tp+fn)>0 else 0.0
        f = 2*p*r/(p+r) if (p+r)>0 else 0.0
        prec.append(p); rec.append(r); f1.append(f); sup.append(cm[i,:].sum())
    report = pd.DataFrame({'precision':prec,'recall':rec,'f1-score':f1,'support':sup}, index=classes)
    return cm, acc, report

def evaluate_model(feature_list, ks=KS_TO_EVALUATE, model_name='model'):
    cols = feature_list
    Xi = X_scaled[cols].values
    Xtr, Xte, ytr, yte = stratified_train_test_split(Xi, y_all, test_size=TEST_SIZE, random_state=RANDOM_SEED)
    print(f"{model_name}: признаки ({len(cols)}): {cols}")
    print_split_summary(ytr, yte, label=f"{model_name} split")
    knn = KNNFromScratch().fit(Xtr, ytr)
    results = []
    for k in ks:
        ypred = knn.predict(Xte, k=k)
        cm, acc, report = confusion_and_report(yte, ypred)
        results.append({'k':k,'accuracy':acc,'confusion_matrix':cm,'report':report,'y_pred':ypred,'y_true':yte})
        print(f"{model_name}: k={k} acc={acc:.4f}")
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5*n,4), dpi=150)
    if n==1: axes=[axes]
    classes = np.unique(y_all)
    for i,res in enumerate(results):
        ax = axes[i]; cm = res['confusion_matrix']
        ax.imshow(cm, interpolation='nearest', cmap='Blues')
        ax.set_title(f'k={res["k"]} acc={res["accuracy"]:.3f}')
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')
        ax.set_xticks(np.arange(len(classes))); ax.set_yticks(np.arange(len(classes)))
        for (r,c), val in np.ndenumerate(cm):
            ax.text(c, r, int(val), ha='center', va='center')
    fname = sanitize_filename(f'confusion_{model_name}_' + '_'.join([c[:10] for c in cols[:5]])) + '.png'
    p = os.path.join(PLOT_DIR, fname)
    plt.savefig(p, bbox_inches='tight')
    plt.close()
    return results

results_model1 = evaluate_model(random_features, KS_TO_EVALUATE, model_name='model1')
results_model2 = evaluate_model(fixed_features, KS_TO_EVALUATE, model_name='model2')

def save_results(results, model_name):
    rows=[]
    for res in results:
        rows.append({'k':res['k'], 'accuracy':res['accuracy']})
        pd.DataFrame({'y_true':res['y_true'], 'y_pred':res['y_pred']}).to_csv(
            os.path.join(OUTPUT_DIR, sanitize_filename(f'{model_name}_preds_k{res["k"]}.csv')), index=False)
        pd.DataFrame(res['confusion_matrix']).to_csv(
            os.path.join(OUTPUT_DIR, sanitize_filename(f'{model_name}_conf_k{res["k"]}.csv')), index=False)
        res['report'].to_csv(os.path.join(OUTPUT_DIR, sanitize_filename(f'{model_name}_report_k{res["k"]}.csv')))
    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, f'{model_name}_accuracy_summary.csv'), index=False)

save_results(results_model1, 'model1')
save_results(results_model2, 'model2')
stats_table.to_csv(os.path.join(OUTPUT_DIR, 'statistics_table.csv'))
