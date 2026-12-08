"""Curvas reales de entrenamiento del DQN evaluado (v3), 20 000 episodios por mapa."""
import csv, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

AZUL, NARANJA, GRIS, TEXTO = '#257de0', '#f47230', '#9c9c9c', '#333333'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': GRIS, 'axes.labelcolor': TEXTO,
                     'xtick.color': TEXTO, 'ytick.color': TEXTO, 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 1.2})

def media_movil(x, w):
    x = np.asarray(x, float)
    c = np.cumsum(np.insert(np.nan_to_num(x), 0, 0))
    n = np.cumsum(np.insert(~np.isnan(x), 0, 0))
    out = np.full(len(x), np.nan)
    out[w-1:] = (c[w:] - c[:-w]) / np.maximum(n[w:] - n[:-w], 1)
    return out

fig, ax = plt.subplots(4, 3, figsize=(6.5, 7.2), sharex=True)
for j, m in enumerate((1, 2, 3)):
    R = list(csv.DictReader(open(f'resultados/dqn_v3/mapa_{m}/episodios.csv')))
    ep = np.arange(len(R))
    exito = np.array([r['llego'] == 'True' for r in R], float) * 100
    eps = np.array([float(r['epsilon']) for r in R]) * 100
    ret = np.array([float(r['retorno']) for r in R])
    pot = np.array([float(r['retorno_potencial']) for r in R])
    perd = np.array([float(r['perdida_media']) for r in R])
    pasos = np.array([int(r['pasos']) for r in R], float)
    a = ax[0, j]
    a.plot(ep, media_movil(exito, 100), color=AZUL, alpha=0.3, lw=0.6)
    a.plot(ep, media_movil(exito, 500), color=AZUL, label='Éxito')
    a.plot(ep, eps, color=GRIS, ls='--', label=r'$\varepsilon_{\mathrm{exp}}$')
    a.set_ylim(0, 100)
    a = ax[1, j]
    a.plot(ep, media_movil(ret, 500), color=AZUL, label='Recompensa del entorno')
    a.plot(ep, media_movil(ret + pot, 500), color=NARANJA, label='Con el término de distancia')
    a = ax[2, j]
    a.plot(ep, media_movil(perd, 100), color=AZUL, alpha=0.3, lw=0.6)
    a.plot(ep, media_movil(perd, 500), color=AZUL)
    a = ax[3, j]
    a.plot(ep, media_movil(pasos, 500), color=AZUL)
    ax[0, j].set_title(f'Mapa {m}', fontsize=9, color=TEXTO)
    ax[3, j].set_xlabel('Episodio')
    ax[3, j].set_xticks([0, 10000, 20000]); ax[3, j].set_xticklabels(['0', '10 000', '20 000'])
    for a in ax[:, j]:
        a.axvline(15000, color=GRIS, lw=0.6, ls=':')
        a.grid(axis='y', color='#e6e6e6', lw=0.5)
etiquetas = ['(a) Éxito (%)', '(b) Retorno por episodio', '(c) Pérdida de Huber', '(d) Pasos por episodio']
for i, t in enumerate(etiquetas):
    ax[i, 0].set_ylabel(t)
for i in (1, 2, 3):
    lo = min(a.get_ylim()[0] for a in ax[i]); hi = max(a.get_ylim()[1] for a in ax[i])
    for a in ax[i]: a.set_ylim(lo, hi)
ax[0, 0].legend(frameon=False, fontsize=7, loc='upper left')
ax[1, 0].legend(frameon=False, fontsize=7, loc='lower right')
fig.tight_layout(h_pad=0.6, w_pad=0.6)
os.makedirs('resultados/figuras_metodologia', exist_ok=True)
fig.savefig('resultados/figuras_metodologia/dqn_curvas_entrenamiento.pdf')
