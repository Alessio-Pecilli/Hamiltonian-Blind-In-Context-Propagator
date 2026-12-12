"""Publish the finished HPC runs to the dashboard. Run on the LOGIN node (needs internet), from the code folder:
    python scripts/hpc/publish.py      # token from ~/.hbicp_gh_token or $GH_TOKEN
Mirrors the Colab publish cell: n8_resid_wide and n8_resid_long (n8_ref/n8_resid come along for comparison if present),
then n10_small and n12_small (no oracle baselines there, so the sample rollout uses persistence/dmd/dmd4 only).
OFFLINE=1 (inside a job, scripts/hpc/publish.sbatch: compute nodes have no internet and the login node a 600 s CPU limit):
build and commit the exports only; then run this script again on the login node to push them."""
import json, os, shutil, subprocess, sys

OFFLINE = os.environ.get("OFFLINE") == "1"

tok = os.environ.get("GH_TOKEN")
tf = os.path.expanduser("~/.hbicp_gh_token")  # chmod 600, created once by the user; never committed
if not tok and os.path.exists(tf):
    tok = open(tf).read().strip()
if not tok and not OFFLINE:
    sys.exit("no token: put it in ~/.hbicp_gh_token (see README_HPC.md) or set GH_TOKEN")
run = lambda a, **k: subprocess.run(a, check=True, **k)
if not OFFLINE: run(["git", "remote", "set-url", "origin", f"https://{tok}@github.com/Alessio-Pecilli/Hamiltonian-Blind-In-Context-Propagator.git"])
run(["git", "config", "user.name", "Alessio Pecilli"]); run(["git", "config", "user.email", "alessiopecilli@gmail.com"])
N8 = dict(data="datasets/n8/test.h5", base=["persistence", "dmd", "dmd4", "oracle", "hl_oracle"])
BIG = dict(base=["persistence", "dmd", "dmd4"])
jobs = [("n8_resid_wide", ["n8_ref", "n8_resid", "n8_resid_wide", "hl_fair"], "n8 residual, modello grande (d=256, L=6, m=64), 20k step (HPC)",
         "Residual anchor, modello di dimensione hpc, n=8, 20000 step. Verifica se il limite e la capacita. HL equo ricalcolato dopo la correzione di ehrenfest_system."),
        ("n8_resid_long", ["n8_ref", "n8_resid", "n8_resid_long"], "n8 residual, 60k step (HPC)",
         "Residual anchor, modello locale, 60000 step invece di 20000. Verifica se il limite e la durata del training."),
        ("n10_small", ["n10_resid", "n10_small", "hl_fair_n10"], "n10: modello piccolo vs grande vs DMD (HPC)",
         "n=10 qubit, 8000 hamiltoniane, 40000 step, residual anchor. Modello piccolo (d=128, L=3, m=32, 1.45M param) a confronto con il grande (d=256, L=6, m=64) e con DMD. HL equo (5 traiettorie, T=64) per riferimento."),
        ("n12_small", ["n10_small", "n12_small"], "n12: modello piccolo vs DMD (HPC)",
         "n=12 qubit, 3000 traiettorie di training, 40000 step, residual anchor, modello piccolo (d=128, L=3, m=32). Confronto con DMD e persistence. n10_small incluso come riferimento."),
        # (src, shown name, model only): the two result sets get readable names, baselines appear once
        ("n10_small_norm", [("n10_small", "n10_small_rel", "perdita standard", False), ("n10_small_norm", "n10_small_norm", "perdita normalizzata", True)],
         "n10: perdita normalizzata vs standard vs DMD, metriche relative (HPC)",
         "n=10 qubit, modello piccolo (d=128, L=3, m=32), 40000 step. Perdita standard contro perdita normalizzata sull'ampiezza del segnale vero (soglia 0.03). Metriche relative: errore diviso per l'ampiezza (k*_rel, soglia 25%) e correlazione previsto-vero, su nodi e correlatori di coppia. La traiettoria di esempio usa il modello con perdita normalizzata."),
        ("n10_small_roll", [("n10_small", "n10_small_rel", "previsione in un colpo solo", False),
                            ("n10_small", "n10_small_blk32", "a blocchi da 32, senza nuovo training", True),
                            ("n10_small_varh", "n10_small_varh", "orizzonte variabile fino a 64", True),
                            ("n10_small_roll", "n10_small_roll", "roll out alternato, blocchi da 16", True)],
         "n10: roll out a blocchi e orizzonte variabile (HPC)",
         "n=10 qubit, modello piccolo (d=128, L=3, m=32), 40000 step, perdita standard. (1) modello di riferimento, previsione dei 64 passi in un colpo solo; (2) lo stesso modello valutato a blocchi da 32 passi rimessi nel contesto; (3) training con orizzonte estratto a caso tra 8 e 64 passi; (4) training a blocchi da 16 passi (4 blocchi) con scheduled sampling: il blocco rimesso nel contesto e' la previsione del modello con probabilita' crescente da 0 a 1 nella prima meta' del training; valutato a blocchi. (3) e (4) con contesto di training fino a 96 invece di 128 (le traiettorie di training sono lunghe 161). La traiettoria di esempio usa il modello (4), a blocchi."),
        ("n10_sets_roll", [("n10_sets_roll", "n10_sets_roll", "64 hamiltoniane, test su hamiltoniane nuove", False),
                           ("n10_small_roll", "n10_small_roll_on_sets", "8000 hamiltoniane, stesso test", True)],
         "n10: training su 64 hamiltoniane fisse, test su hamiltoniane nuove (HPC)",
         "n=10 qubit, modello piccolo, roll out a blocchi da 16 (come la voce precedente), 40000 step. Training su 64 hamiltoniane fisse (grafo, J, h), 125 stati iniziali ciascuna; test su 20 hamiltoniane mai viste, 25 stati ciascuna. Confronto con lo stesso modello addestrato su 8000 hamiltoniane diverse (una traiettoria ciascuna). Baseline: DMD stimato sul contesto (dmd) e libreria di 64 operatori DMD, uno per hamiltoniana di training, combinati con pesi stimati sul contesto (dmd_lib)."),
        ("n10_sets_roll_seen", [("n10_sets_roll", "n10_sets_roll_seen", "64 hamiltoniane, test su hamiltoniane viste", False)],
         "n10: training su 64 hamiltoniane fisse, test sulle stesse con stati nuovi (HPC)",
         "Come la voce precedente, ma il test usa le 64 hamiltoniane del training con stati iniziali nuovi (8 per hamiltoniana): misura quanto si perde passando a parametri mai visti.")]
extra = {"n8_resid_wide": N8, "n8_resid_long": N8, "n10_small": dict(BIG, data="datasets/n10/test.h5"), "n12_small": dict(BIG, data="datasets/n12/test.h5"),
         "n10_small_norm": dict(BIG, data="datasets/n10/test.h5"), "n10_small_roll": dict(BIG, data="datasets/n10/test.h5", block=16),
         "n10_sets_roll": dict(base=["persistence", "dmd", "dmd_lib"], data="datasets/n10sets/test.h5", block=16),
         "n10_sets_roll_seen": dict(base=["persistence", "dmd", "dmd_lib"], data="datasets/n10sets/test_seen.h5", block=16, ckpt="runs/n10_sets_roll/last.pt")}
FAMS = {"tfim": "TFIM su grafo casuale", "xxz": "XXZ su grafo casuale", "heisenberg": "Heisenberg disordinato", "lr_ising": "Ising a lungo raggio",
        "chain": "catena TFIM uniforme (vecchio progetto)", "chain_dis": "catena TFIM con J disordinati (vecchio progetto)"}
MIXB = dict(base=["persistence", "dmd", "dmd4"], block=16, ckpt="runs/n10_mix_roll/last.pt")
jobs.append(("n10_mix_roll", [("n10_mix_roll", "n10_mix_roll", "training su 6 famiglie, test misto", False),
                              ("n10_small_roll", "n10_small_roll_on_mix", "training solo TFIM, stesso test", True)],
             "n10: training su 6 famiglie di hamiltoniane, test misto (HPC)",
             "n=10 qubit, modello piccolo, roll out a blocchi da 16. Training su 12000 hamiltoniane di sei famiglie (2000 ciascuna): TFIM, XXZ e Heisenberg disordinato su grafo casuale, Ising a lungo raggio, catene TFIM aperte del vecchio progetto (uniforme e con J disordinati). Test su 600 hamiltoniane nuove delle stesse famiglie. Confronto con il modello addestrato solo su TFIM e con DMD."))
extra["n10_mix_roll"] = dict(MIXB, data="datasets/n10mix/test.h5")
jobs.append(("n10_mix_roll_on_n10", [("n10_small_roll", "n10_small_roll", "training solo TFIM", False), ("n10_mix_roll", "n10_mix_roll_on_n10", "training su 6 famiglie", True)],
             "n10: training su 6 famiglie, test sul TFIM originale (HPC)", "Il modello addestrato sulle sei famiglie valutato sul test TFIM delle voci precedenti: quanto costa la varieta sul caso di partenza."))
extra["n10_mix_roll_on_n10"] = dict(MIXB, data="datasets/n10/test.h5")
for fam, desc in FAMS.items():
    jobs.append((f"n10_mix_roll_on_{fam}", [(f"n10_mix_roll", f"n10_mix_roll_on_{fam}", "training su 6 famiglie", False),
                                            ("n10_small_roll", f"n10_small_roll_on_{fam}", "training solo TFIM", True)],
                 f"n10: training su 6 famiglie, test su {desc} (HPC)", f"Come la voce del test misto, ma il test contiene solo la famiglia: {desc} (300 hamiltoniane nuove)."))
    extra[f"n10_mix_roll_on_{fam}"] = dict(MIXB, data=f"datasets/n10mix/test_{fam}.h5")
jobs.append(("n10_small_roll_we4", [("n10_small_roll", "n10_small_roll", "peso correlatori 1 (riferimento)", False),
                                    ("n10_small_roll_we4", "n10_small_roll_we4", "peso correlatori 4", True)],
             "n10: correlatori pesati 4 volte nella perdita (HPC)",
             "Come il roll out a blocchi da 16, ma l'errore sui correlatori di coppia pesa 4 volte (stessa scala dei termini a un qubit). Sonda lineare di h, J e grafo attiva con stop-gradient: non entra nel modello, misura solo quanto i parametri si leggono dalle feature."))
extra["n10_small_roll_we4"] = dict(BIG, data="datasets/n10/test.h5", block=16)
for st in (128, 64):
    jobs.append((f"n10_small_roll_start{st}", [("n10_small_roll", f"n10_small_roll_start{st}", f"previsione dal passo {st}", False)],
                 f"n10: contesto variabile, previsione sempre dal passo {st} (HPC)",
                 f"Il modello a blocchi da 16 rivalutato con tutti i contesti che finiscono al passo {st} (finestra t0 = {st} - T): separa la lunghezza del contesto dal punto della traiettoria. La traiettoria di esempio parte invece da t = 0."))
    extra[f"n10_small_roll_start{st}"] = dict(BIG, data="datasets/n10/test.h5", block=16, ckpt="runs/n10_small_roll/last.pt")
jobs.append(("n10_grp_swap", [("n10_grp_base", "n10_grp_base", "coppie, senza perdita di scambio", False),
                              ("n10_grp_swap", "n10_grp_swap", "coppie, con perdita di scambio", True),
                              ("n10_small_roll_we4", "n10_small_roll_we4", "8000 hamiltoniane indipendenti", True)],
             "n10: generatore condiviso tra traiettorie della stessa hamiltoniana (HPC)",
             "Training su 2000 hamiltoniane TFIM con 4 stati iniziali ciascuna, batch di coppie di traiettorie della stessa hamiltoniana. Con perdita di scambio ogni finestra e prevista anche con il generatore della compagna, cosi il generatore deve dipendere dall'hamiltoniana e non dallo stato. Test su traiettorie singole di hamiltoniane nuove, senza nessuna informazione in piu. Correlatori pesati 4 volte in tutti e tre i run."))
extra["n10_grp_swap"] = dict(BIG, data="datasets/n10/test.h5", block=16)
jobs.append(("n10_grp_swap_start128", [("n10_grp_base", "n10_grp_base_start128", "coppie, senza perdita di scambio", False),
                                       ("n10_grp_swap", "n10_grp_swap_start128", "coppie, con perdita di scambio", True)],
             "n10: generatore condiviso, previsione sempre dal passo 128 (HPC)",
             "I due modelli della voce precedente con tutti i contesti che finiscono al passo 128: se il generatore identifica il sistema, l'errore relativo deve scendere al crescere del contesto."))
extra["n10_grp_swap_start128"] = dict(BIG, data="datasets/n10/test.h5", block=16, ckpt="runs/n10_grp_swap/last.pt")
for r, w in (("n10_small_roll", "peso correlatori 1"), ("n10_small_roll_we4", "peso correlatori 4")):
    jobs.append((f"{r}_on_train", [(r, r, "test: hamiltoniane nuove", False), (r, f"{r}_on_train", "training: traiettorie gia viste", True)],
                 f"n10: errore sul training contro errore sul test, {w} (HPC)",
                 "Lo stesso modello valutato su 500 traiettorie del training e sul test (contesto fino a 64: le traiettorie di training sono lunghe 161). "
                 "Se l'errore sui correlatori e alto anche sul training, il limite e di ottimizzazione o di capacita, non di generalizzazione."))
    extra[f"{r}_on_train"] = dict(BIG, data="datasets/n10/train.h5", block=16, ckpt=f"runs/{r}/last.pt")
for fam, desc in FAMS.items():
    jobs.append((f"n10_fam_{fam}", [(f"n10_fam_{fam}", f"n10_fam_{fam}", "training solo su questa famiglia", False),
                                    ("n10_mix_roll", f"n10_mix_roll_on_{fam}", "training su 6 famiglie", True)],
                 f"n10: modello di una sola famiglia contro modello su 6 famiglie, test su {desc} (HPC)",
                 f"Modello piccolo, roll out a blocchi da 16, 40000 step, addestrato solo sulle 2000 hamiltoniane {desc} del dataset misto; "
                 "confrontato con il modello addestrato su tutte e sei le famiglie (stessi dati piu le altre cinque famiglie), sullo stesso test."))
    extra[f"n10_fam_{fam}"] = dict(base=["persistence", "dmd", "dmd4"], block=16, data=f"datasets/n10mix/test_{fam}.h5")
jobs.append(("n10_grp_pool4_k8", [("n10_grp_pool4", "n10_grp_pool4", "media su 4 in training, test su 1 traiettoria", False)]
             + [("n10_grp_pool4", f"n10_grp_pool4_k{k}", f"media su 4 in training, test con media su {k}", True) for k in (2, 4, 8)]
             + [("n10_grp_base", f"n10_grp_base_k{k}", f"senza media in training, test con media su {k}", True) for k in (1, 4)],
             "n10: generatore medio su piu traiettorie della stessa hamiltoniana, in training e in test (HPC)",
             "Training su 2000 hamiltoniane TFIM con 4 stati iniziali ciascuna, a gruppi di 4 traiettorie della stessa hamiltoniana: "
             "ogni traiettoria e prevista con la media dei generatori del gruppo. In test si danno al modello K traiettorie della "
             "stessa hamiltoniana nuova (K = 1, 2, 4, 8; 20 hamiltoniane con 25 stati ciascuna) e ognuna e prevista con il generatore "
             "medio. Confronto: il modello addestrato a coppie senza media, con la media solo in test."))
extra["n10_grp_pool4_k8"] = dict(BIG, data="datasets/n10sets/test.h5", block=16, ckpt="runs/n10_grp_pool4/last.pt")
jobs.append(("n10_ls_roll", [("n10_small_roll_we4", "n10_small_roll_we4", "rete di riferimento", False),
                              ("n10_ls_roll", "n10_ls_roll", "rete con stima dei coefficienti in ingresso", True)],
             "n10: stima dei coefficienti ai minimi quadrati dal contesto come ingresso della rete (HPC)", 'Stima ai minimi quadrati dei coefficienti di una hamiltoniana generica a 1 e 2 corpi (tutti i 435 coefficienti, nessuna ipotesi di famiglia), fatta solo sulle medie e sui correlatori del contesto (equazioni di Ehrenfest dei termini a un qubit, regolarizzazione ridge per i contesti corti); la stima entra nel generatore come ingresso in piu, e lo stato latente iniziale usa anche le informazioni di coppia. Per il resto come il modello di riferimento: modello piccolo, roll out a blocchi da 16, correlatori pesati 4 volte, 40000 step.'))
extra["n10_ls_roll"] = dict(BIG, data="datasets/n10/test.h5", block=16)
jobs.append(("n10_ls_roll_start128", [("n10_small_roll_we4", "n10_small_roll_we4_start128", "rete di riferimento", False),
                                      ("n10_ls_roll", "n10_ls_roll_start128", "rete con stima dei coefficienti in ingresso", True)],
             "n10: stima dei coefficienti come ingresso della rete, previsione sempre dal passo 128 (HPC)",
             "Le due reti della voce precedente con tutti i contesti che finiscono al passo 128: il contesto non parte piu da uno stato prodotto."))
extra["n10_ls_roll_start128"] = dict(BIG, data="datasets/n10/test.h5", block=16, ckpt="runs/n10_ls_roll/last.pt")
for sfx, where in (("", "contesto che parte da t = 0 (stato iniziale prodotto)"), ("_start128", "tutti i contesti che finiscono al passo 128 (stato iniziale entangled)")):
    jobs.append((f"n10_exact{sfx}", [("n10_small_roll_we4", "n10_small_roll_we4" + sfx, "rete di riferimento", True),
                                      ("hl_fair_exact", f"n10_exact{sfx}", "simulazione esatta", False)],
                 f"n10: simulazione esatta con coefficienti e stato stimati dal contesto, {where} (HPC)", 'Nessuna rete. Dal solo contesto si stimano i coefficienti della hamiltoniana generica a 1 e 2 corpi (minimi quadrati) e lo stato quantistico completo (1024 ampiezze), poi si simula esattamente. Tre varianti: coefficienti fissi e solo lo stato adattato al contesto; coefficienti e stato adattati insieme; generatore libero (qualunque matrice hermitiana 1024x1024, nessuna struttura a 1 e 2 corpi) e stato adattati insieme, cioe spazio latente non compresso. Lo stato parte dallo stato prodotto letto al primo passo del contesto, poi viene adattato. 12 traiettorie di test. Il modello e quello di riferimento (rete senza stima).'))
    extra[f"n10_exact{sfx}"] = dict(base=["persistence", "dmd"], data="datasets/n10/test.h5", block=16, ckpt="runs/n10_small_roll_we4/last.pt")
jobs.append(("n10_ls_pool4_k8", [("n10_grp_pool4", "n10_grp_pool4", "senza stima, test su 1 traiettoria", False)]
             + [("n10_ls_pool4", "n10_ls_pool4", "con stima, test su 1 traiettoria", True)]
             + [("n10_ls_pool4", f"n10_ls_pool4_k{k}", f"con stima, test con {k} traiettorie", True) for k in (2, 4, 8)]
             + [("n10_grp_pool4", "n10_grp_pool4_k8", "senza stima, test con 8 traiettorie", True)],
             "n10: stima dei coefficienti come ingresso della rete, con piu traiettorie della stessa hamiltoniana (HPC)",
             "Come la voce del generatore medio su gruppi di 4 traiettorie, con in piu la stima ai minimi quadrati dei coefficienti in ingresso; "
             "con K traiettorie della stessa hamiltoniana la stima usa le equazioni di tutte e K insieme (scenario di laboratorio: piu preparazioni dello stesso sistema). "
             "Test su 20 hamiltoniane nuove con 25 stati ciascuna."))
extra["n10_ls_pool4_k8"] = dict(BIG, data="datasets/n10sets/test.h5", block=16, ckpt="runs/n10_ls_pool4/last.pt")
for sfx, where in (("", "contesto che parte da t = 0"), ("_start128", "tutti i contesti che finiscono al passo 128")):
    jobs.append((f"n10_state{sfx}", [("n10_small_roll_we4", "n10_small_roll_we4" + sfx, "rete di riferimento", True),
                                      ("hl_fair_state", f"n10_state{sfx}", "stato appreso", False)],
                 f"n10: prova preliminare di un modello che impara lo stato quantistico, {where} (HPC)", "Prova preliminare di un modello che impara lo STATO quantistico dal contesto: il corpo transformer legge le medie e i correlatori passati e una testa scrive lo stato all'ultimo istante come MPS (dimensione di legame 32, sufficiente per qualunque stato di 10 qubit), partendo dallo stato prodotto letto dalle medie a un qubit. Addestrato su 4000 traiettorie con lo stato vero della simulazione (fedelta) e con la coerenza con le osservabili; in test vede solo le osservabili. Previsioni: lo stato stimato evoluto con l'hamiltoniana vera (state_trueH), con quella stimata ai minimi quadrati dal contesto (state_lsH), oppure usato come punto di partenza per adattare insieme stato e hamiltoniana al contesto (state_joint). Riferimenti: stato vero con hamiltoniana stimata (true_lsH) e stato vero perturbato a fedelta 0,5 poi adattato (pert_joint: dice se lo stato e ricostruibile dal contesto). 12 traiettorie di test."))
    extra[f"n10_state{sfx}"] = dict(base=["persistence", "dmd"], data="datasets/n10/test.h5", block=16, ckpt="runs/n10_small_roll_we4/last.pt")
for fam, desc in FAMS.items():
    jobs.append((f"n10_fam_{fam}_start64", [(f"n10_fam_{fam}", f"n10_fam_{fam}_start64", "training solo su questa famiglia", False),
                                            ("n10_mix_roll", f"n10_mix_roll_on_{fam}_start64", "training su 6 famiglie", True)],
                 f"n10: modello di una famiglia contro modello su 6, previsione sempre dal passo 64, test su {desc} (HPC)",
                 "Come la voce del modello di una sola famiglia contro il modello su 6 famiglie, ma con tutti i contesti (8, 16, 32 e 64 passi) "
                 "che finiscono al passo 64: contesto e previsione restano nei tempi visti in training. La traiettoria di esempio parte invece da t = 0."))
    extra[f"n10_fam_{fam}_start64"] = dict(base=["persistence", "dmd", "dmd4"], block=16, data=f"datasets/n10mix/test_{fam}.h5", ckpt=f"runs/n10_fam_{fam}/last.pt")
for sfx, where, ex in (("", "contesto che parte da t = 0", []),
                       ("_start64", "tutti i contesti che finiscono al passo 64", [])):
    jobs.append((f"n10_small_roll_conn{sfx}", [("n10_small_roll", f"n10_small_roll_conn{sfx}", "rete di riferimento", False)],
                 f"n10: correlatori connessi e prodotto delle medie, {where} (HPC)",
                 "Il modello di riferimento (roll out a blocchi da 16) con contesti di 8, 16, 32 e 64 passi. Oltre all'errore sulle medie e sui correlatori, "
                 "l'errore relativo sulle due parti di ogni correlatore: la parte connessa <s_i s_j> - <s_i><s_j> (la correlazione vera e propria) e il "
                 "prodotto delle medie <s_i><s_j>. Si scelgono con i pulsanti 'connessi relativo' e 'prodotto delle medie relativo'."
                 + (" L'export contiene anche quattro traiettorie d'esempio con contesti di 16 e 32 passi che finiscono al passo 64 (per le figure)." if ex else "")))
    extra[f"n10_small_roll_conn{sfx}"] = dict(BIG, data="datasets/n10/test.h5", block=16, ckpt="runs/n10_small_roll/last.pt", args=ex)
DLN = "Il DLinear globale, come nel lavoro di Perciavalle et al.: un'unica mappa lineare dagli ultimi T + 1 valori ai 64 successivi, uguale per tutte le osservabili, sulla scomposizione tendenza + resto di DLinear, stimata una volta sola (regressione ridge in forma chiusa) su tutte le finestre di tutte le traiettorie di training; in test non si adatta al contesto. "
ARN = ("AR in contesto: o_{t+1} = somma su l < p di a_l o_{t-l}, con gli stessi p coefficienti per tutte le 435 osservabili, stimati con la ridge sul solo contesto di ogni traiettoria e poi iterati "
       "(la forma esatta per una hamiltoniana fissa, con coefficienti dati dallo spettro). p = T/4, T/2, T, e T/2 sui dati centrati sulla media del contesto. ")
for sfx, where, conn in (("", "contesto da t = 0", "n10_small_roll_conn"), ("_start64", "previsione sempre dal passo 64", "n10_small_roll_conn_start64")):
    jobs.append((f"n10_dlinear{sfx}", [("n10_small_roll", conn, "rete di riferimento", False), ("hl_fair_dlinear", f"n10_dlinear{sfx}", "DLinear globale", False),
                                       ("hl_fair_ar", f"n10_arshare{sfx}", "AR in contesto", False)],
                 f"n10: DLinear globale e AR in contesto con coefficienti comuni, contro la rete, TFIM, {where} (HPC)",
                 DLN + "Qui addestrato sulle 8000 traiettorie TFIM del modello di riferimento e confrontato con la rete e con DMD sullo stesso test (500 hamiltoniane nuove). " + ARN))
    extra[f"n10_dlinear{sfx}"] = dict(base=["persistence", "dmd", "dlinear"], data="datasets/n10/test.h5", block=16, ckpt="runs/n10_small_roll/last.pt",
                                      env=dict(HBICP_DLINEAR=os.path.abspath("datasets/n10/dlinear.npz")))
    jobs.append((f"n10mix_dlinear{sfx}", [("hl_fair_dlinear", f"n10mix_dlinear{sfx}", "DLinear, test misto", False), ("hl_fair_ar", f"n10mix_arshare{sfx}", "AR in contesto, test misto", False)]
                 + [("hl_fair_dlinear", f"n10mix_dlinear_{f}{sfx}", f"DLinear, {d}", False) for f, d in FAMS.items()]
                 + [("n10_mix_roll", f"n10_mix_roll_on_{f}{sfx}", f"rete su 6 famiglie, {d}", True) for f, d in FAMS.items()],
                 f"n10: DLinear globale sulle sei famiglie, per famiglia, {where} (HPC)",
                 DLN + "Qui addestrato sulle 12000 traiettorie delle sei famiglie e valutato sul test misto e su ciascuna famiglia; per confronto la rete addestrata sulle sei famiglie, sulle stesse famiglie."))
    extra[f"n10mix_dlinear{sfx}"] = dict(base=["persistence", "dmd", "dlinear"], data="datasets/n10mix/test.h5", block=16, ckpt="runs/n10_mix_roll/last.pt",
                                         env=dict(HBICP_DLINEAR=os.path.abspath("datasets/n10mix/dlinear.npz")))
jobs.append(("n10sets_dlinear", [("hl_fair_dlinear", "n10sets_dlinear", "DLinear, hamiltoniane nuove", False), ("hl_fair_dlinear", "n10sets_dlinear_seen", "DLinear, hamiltoniane viste", False),
                                 ("n10_sets_roll", "n10_sets_roll", "rete, hamiltoniane nuove", True), ("n10_sets_roll", "n10_sets_roll_seen", "rete, hamiltoniane viste", True)],
             "n10: DLinear globale addestrato su 64 hamiltoniane fisse, test su hamiltoniane viste e nuove (HPC)",
             DLN + "Qui addestrato sulle 8000 traiettorie di 64 hamiltoniane fisse (125 stati iniziali ciascuna), il caso del lavoro di Perciavalle et al., e valutato su stati nuovi delle stesse 64 hamiltoniane e su 20 hamiltoniane nuove; per confronto la rete addestrata sugli stessi dati. Contesto da t = 0."))
extra["n10sets_dlinear"] = dict(base=["persistence", "dmd", "dlinear"], data="datasets/n10sets/test.h5", block=16, ckpt="runs/n10_sets_roll/last.pt",
                                env=dict(HBICP_DLINEAR=os.path.abspath("datasets/n10sets/dlinear.npz")))
jobs.append(("n10_small_roll_on_pairs", [("n10_small_roll", "n10_small_roll_on_pairs", "rete di riferimento, stati a coppie", False)],
             "n10: stati iniziali entangled a coppie, rete addestrata su stati prodotto (HPC)",
             "Le stesse 500 hamiltoniane del test principale, ma lo stato iniziale e un prodotto di stati casuali (Haar) di due qubit su coppie scelte a caso, anche lontane: "
             "i correlatori connessi sono grandi fin dall'inizio. La rete e quella di riferimento, addestrata solo su stati prodotto a un qubit: e un test fuori distribuzione, senza nuovo training. "
             "Errore relativo anche sulla parte connessa e sul prodotto delle medie."))
extra["n10_small_roll_on_pairs"] = dict(BIG, data="datasets/n10pairs/test.h5", block=16, ckpt="runs/n10_small_roll/last.pt")
for sfx, where in (("", "contesto da t = 0"), ("_start64", "previsione sempre dal passo 64")):
    jobs.append((f"n10_diss_S{sfx}", [("n10_diss_S", f"n10_diss_S{sfx}", "rete con parte dissipativa S", False), ("n10_diss_noS", f"n10_diss_noS{sfx}", "rete senza S", True),
                                      ("n10_small_roll", f"n10_small_roll_on_diss{sfx}", "rete addestrata sui sistemi chiusi", True)],
                 f"n10: dinamica dissipativa (Lindblad), {where} (HPC)",
                 "Le stesse hamiltoniane TFIM e gli stessi stati iniziali del test principale, piu dissipazione su ogni qubit: smorzamento d'ampiezza e defasamento, "
                 "con tassi estratti a caso per traiettoria tra 0,01 e 0,1 (il modello non li conosce, come l'hamiltoniana). Evoluzione esatta della matrice densita. "
                 "Rete con la parte non hermitiana S del generatore latente attiva, la stessa rete senza S, e la rete di riferimento addestrata sui sistemi chiusi; "
                 "stessa ricetta del modello di riferimento (8000 traiettorie, 40000 passi). Contesti di 8, 16, 32 e 64 passi."))
    extra[f"n10_diss_S{sfx}"] = dict(BIG, data="datasets/n10diss/test.h5", block=16, ckpt="runs/n10_diss_S/last.pt")
jobs.append(("n10_dstrong_S", [("n10_dstrong_S", "n10_dstrong_S", "rete con S, dissipazione forte", False),
                               ("n10_dstrong_noS", "n10_dstrong_noS", "rete senza S, dissipazione forte", True),
                               ("n10_diss_S", "n10_diss_S_on_strong", "rete con S addestrata con dissipazione debole", True),
                               ("n10_diss_noS", "n10_diss_noS_on_strong", "rete senza S addestrata con dissipazione debole", True)],
             "n10: dinamica dissipativa forte (Lindblad), contesto da t = 0 (HPC)",
             "Come la voce sulla dinamica dissipativa, ma con tassi circa dieci volte piu grandi: smorzamento d'ampiezza e defasamento tra 0,1 e 1 "
             "(distribuiti in modo uniforme sul logaritmo), confrontabili con gli accoppiamenti. Serve a vedere se la parte non hermitiana S del generatore "
             "latente diventa necessaria quando la dissipazione e forte. Due reti addestrate su questi dati (con e senza S, stessa ricetta) e, senza nuovo "
             "training, le due reti addestrate con la dissipazione debole. Stesse hamiltoniane e stati iniziali del test principale. Contesti di 8, 16, 32 e 64 passi."))
extra["n10_dstrong_S"] = dict(BIG, data="datasets/n10diss_strong/test.h5", block=16, ckpt="runs/n10_dstrong_S/last.pt")
jobs.append(("n10_dstrong_S_oneshot", [("n10_dstrong_S", "n10_dstrong_S_oneshot", "rete con S, in un colpo solo", False),
                                       ("n10_dstrong_noS", "n10_dstrong_noS_oneshot", "rete senza S, in un colpo solo", True)],
             "n10: dinamica dissipativa forte (Lindblad), previsione in un colpo solo senza roll out a blocchi (HPC)",
             "Le due reti della voce sulla dinamica dissipativa forte (con e senza la parte S), ma i 64 passi sono previsti in un colpo solo dalla dinamica "
             "latente, senza reinserire le previsioni ogni 16 passi: oltre i 16 passi del training e un'estrapolazione. Serve a vedere se, senza S, "
             "la dinamica latente imita il decadimento solo per poco tempo e poi fa ricomparire il segnale. Contesti di 8, 16, 32 e 64 passi."))
extra["n10_dstrong_S_oneshot"] = dict(BIG, data="datasets/n10diss_strong/test.h5", ckpt="runs/n10_dstrong_S/last.pt")
SEEDN = ("Stessa ricetta, stessi dati e stesso numero di passi; cambia solo il seed (inizializzazione dei pesi e ordine delle finestre di training). "
         "Serve a vedere quanto variano i risultati da un training all'altro. Contesti di 8, 16, 32 e 64 passi; le baseline sono quelle del seed 0.")
for sfx, where, s0 in (("", "contesto da t = 0", "n10_small_roll_conn"), ("_start64", "previsione sempre dal passo 64", "n10_small_roll_conn_start64")):
    jobs.append((f"n10_small_roll_seed2{sfx}", [("n10_small_roll", s0, "seed 0 (riferimento)", False)]
                 + [(f"n10_small_roll_seed{k}", f"n10_small_roll_seed{k}{sfx}", f"seed {k}", True) for k in (1, 2)],
                 f"n10: rete di riferimento addestrata con tre seed diversi, TFIM, {where} (HPC)", "La rete di riferimento (TFIM, 8000 hamiltoniane). " + SEEDN))
    extra[f"n10_small_roll_seed2{sfx}"] = dict(BIG, data="datasets/n10/test.h5", block=16, ckpt="runs/n10_small_roll_seed2/last.pt")
jobs.append(("n10_mix_roll_seed2", [("n10_mix_roll", "n10_mix_roll", "seed 0", False)] + [(f"n10_mix_roll_seed{k}", f"n10_mix_roll_seed{k}", f"seed {k}", True) for k in (1, 2)],
             "n10: rete su sei famiglie addestrata con tre seed diversi, test misto, contesto da t = 0 (HPC)", "La rete addestrata sulle sei famiglie (12000 hamiltoniane). " + SEEDN))
extra["n10_mix_roll_seed2"] = dict(MIXB, data="datasets/n10mix/test.h5", ckpt="runs/n10_mix_roll_seed2/last.pt")
jobs.append(("n10sets_dlinear_set_seen", [("hl_fair_dlinear", "n10sets_dlinear_set_seen", "DLinear per hamiltoniana", False),
                                          ("hl_fair_dlinear", "n10sets_dlinear_seen", "DLinear globale", False),
                                          ("n10_sets_roll", "n10_sets_roll_seen", "rete, contesti fino a 64 passi", False),
                                          ("n10_sets_roll", "n10_sets_roll_seen_T96", "rete, contesto di 96 passi", True)],
             "n10: DLinear per singola hamiltoniana (protocollo di Perciavalle), test sulle 64 hamiltoniane del training con stati nuovi (HPC)",
             "Il protocollo di Perciavalle et al. sui nostri dati: una mappa DLinear per ciascuna delle 64 hamiltoniane di training, stimata solo sulle sue 125 "
             "traiettorie, e usata sugli stati iniziali nuovi della stessa hamiltoniana (sa quale hamiltoniana sta prevedendo). Contesti fino a 96 passi, cioe 9,6 "
             "unita di tempo, come la finestra di 500 passi da 0,02 di quel lavoro. Confronto con il DLinear globale (una mappa sola per tutte le 64) e con la rete "
             "addestrata sulle stesse 64 hamiltoniane, senza sapere quale sta prevedendo. Contesto da t = 0."))
extra["n10sets_dlinear_set_seen"] = dict(base=["persistence", "dmd", "dmd_lib"], data="datasets/n10sets/test_seen.h5", block=16, ckpt="runs/n10_sets_roll/last.pt")
os.environ.setdefault("HBICP_DMD_LIB", os.path.abspath("datasets/n10sets/dmd_lib.npy"))
for name, keep, label, notes in jobs:
    marker = f"results/{name}/.published"
    if os.path.exists(marker): print(name, "gia pubblicato"); continue
    if not os.path.exists(f"results/{name}/results.json"): print(name, "skip: manca results.json"); continue
    shutil.rmtree("stage_publish", ignore_errors=True)
    for k in keep:
        run_k, res_k, show, model_only = k if isinstance(k, tuple) else (k, k, k, False)
        if not os.path.exists(f"results/{res_k}/results.json"): continue
        os.makedirs(f"stage_publish/runs/{show}", exist_ok=True); os.makedirs(f"stage_publish/results/{show}")
        if not run_k.startswith("hl_fair"):
            for f in ["config.json", "log.jsonl", "last.pt"]:
                if os.path.exists(f"runs/{run_k}/{f}"): shutil.copy(f"runs/{run_k}/{f}", f"stage_publish/runs/{show}")
        res = json.load(open(f"results/{res_k}/results.json"))
        if model_only: res = {m: v for m, v in res.items() if m.startswith("model")}
        json.dump(res, open(f"stage_publish/results/{show}/results.json", "w"))
    if not OFFLINE: run(["git", "pull", "--rebase", "-q"])
    r = subprocess.run(env=dict(os.environ, **extra[name].get("env", {})), args=[sys.executable, "-m", "tools.publish_dashboard", "--label", label, "--notes", notes, "--runs", "stage_publish/runs",
        "--results", "stage_publish/results", "--data", extra[name]["data"], "--ckpt", extra[name].get("ckpt", f"runs/{name}/last.pt"), "--baselines", *extra[name]["base"],
        "--T", "32", "--horizon", "64", "--sample", "0", "--keep", "100", *(["--no-push"] if OFFLINE else []), *(["--block", str(extra[name]["block"])] if "block" in extra[name] else []), *extra[name].get("args", [])])
    if r.returncode == 0: open(marker, "w").close()
    shutil.rmtree("stage_publish", ignore_errors=True)

if OFFLINE: sys.exit(0)
try:
    run(["git", "pull", "--rebase", "-q"]); run(["git", "push", "-q"])  # exports committed by an OFFLINE job
finally:  # do not leave the token in .git/config
    run(["git", "remote", "set-url", "origin", "https://github.com/Alessio-Pecilli/Hamiltonian-Blind-In-Context-Propagator.git"])
