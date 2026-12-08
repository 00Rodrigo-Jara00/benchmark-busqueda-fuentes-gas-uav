"""Gemela ideal del DQN sobre las 270 instancias formales.

Corre el modelo evaluado (resultados/dqn_v3) con el PilotoIdeal del
entrenamiento, con el arrastre del mapa, sobre las mismas claves formales que
Gazebo, y compara exito, pasos y duracion con la tabla formal.
"""
import csv, math, sys
import numpy as np
from tesis_sim.config import cargar_entorno_comun, cargar_escenario, cargar_protocolo
from tesis_sim.entorno import UAVEnv
from tesis_sim.episodio import correr_episodio, crear_estrategia
from tesis_sim.piloto import PilotoIdeal
from tesis_sim.semillas import ClaveCorrida
sys.path.insert(0, 'scripts')
from correr_baselines_gazebo import configuracion

comun = cargar_entorno_comun()
prot = cargar_protocolo('protocolo.yaml', comun)
gz = {(int(r['mapa_id']), int(r['nivel_ruido_idx']), int(r['repeticion'])): r
      for r in csv.DictReader(open('resultados/e6/formal/tabla.csv'))
      if r['estrategia'] == 'dqn' and r['downwash'] == 'False'}
out = csv.writer(open(sys.argv[1], 'w'))
out.writerow(['mapa', 'nivel', 'rep', 'exito_ideal', 'pasos_ideal', 't_ideal',
              'exito_gz', 'pasos_gz', 't_gz', 'bloq_ideal'])
for m in (1, 2, 3):
    esc = cargar_escenario(f'mapa_{m}.yaml', comun)
    for n in range(3):
        for rep in range(30):
            env = UAVEnv(esc, comun, prot,
                         PilotoIdeal(comun.uav.velocidad_max_horizontal,
                                     comun.uav.velocidad_max_vertical,
                                     k_arrastre=esc.viento.k_arrastre_uav),
                         multiplicador_ruido=prot.multiplicadores_ruido[n])
            ep = correr_episodio(env, crear_estrategia(configuracion(prot, 'dqn', 6)),
                                 ClaveCorrida('dqn', esc.id, n, rep, 'formal'))
            g = gz[(m, n, rep)]
            t_ideal = ep.observaciones[-1].t if ep.observaciones else 0
            out.writerow([m, n, rep, int(ep.exito), len(ep.acciones),
                          getattr(ep, 't_final', ''), int(g['exito'] == 'True'),
                          g['pasos'], g['t_final'], ep.pasos_bloqueados])
    print('mapa', m, 'listo', flush=True)
