# Roadmap — versiunea portabilă (OpenShift)

Ce urmează după etapele 1–4 (registry YAML, proxy, chei, conversații, imagine, chart). Ordinea
e orientativă; fiecare punct spune de ce depinde.

## 1. Legarea la gateway

Depinde de răspunsurile colegului care are gateway-ul: ce ajunge în `Authorization` (cheia
neschimbată sau un token temporar), namespace-ul și label-urile pod-urilor lui, timeout-ul și
dacă face buffering la stream-uri, dacă păstrează prefixul căii.

| | ce | când |
|---|---|---|
| 1.1 | identitatea din alt header (`MOE_ROUTER_IDENTITY_HEADER`) sau din `sub` al unui JWT | doar dacă gateway-ul nu trimite cheia neschimbată |
| 1.2 | `MOE_ROUTER_ROOT_PATH` | doar dacă gateway-ul păstrează un prefix (`/moe/v1/...`) |
| 1.3 | keep-alive pe stream (`: keep-alive` cât se așteaptă un loc / primul token) | doar dacă gateway-ul taie conexiunile inactive și nu-și poate mări timeout-ul |
| 1.4 | `X-Request-Id` preluat de la gateway, în loguri, în răspuns și spre model | oricum |
| 1.5 | secret între gateway și router (`X-Gateway-Secret`), a doua protecție pe lângă NetworkPolicy | oricum |
| 1.6 | loguri JSON (`MOE_ROUTER_LOG_FORMAT=json`) | oricum |

## 2. Monitorizare

- `/metrics` Prometheus: cereri și durate per model / user, timp la rând și până la primul token,
  fallback-uri și motivul lor, 429 / 503, locuri ocupate per model, coada indexerului.
- ServiceMonitor în chart; dashboard Grafana.
- Tokeni consumați per user și pe `/v1/chat/completions` (la conversații se salvează deja).
- Opțional: verificare adaptivă a modelelor (cele căzute mai des, cele up mai rar).

## 3. Harness de antrenare a clasificatoarelor (categorii noi)

Scop: o categorie nouă (ex. `legal`, `data-analysis`) adăugată într-un singur loc, apoi
dataset → antrenare → evaluare → publicare → router, reproductibil, fără pași manuali.

Ce există azi: `research/laya/` (git-ignored, doar local): `build_domain_dataset.py`,
`build_complexity_dataset.py`, `*_additions.py`, `train_laya.py`, `eval_laya.py`, plus
`research/classifier_eval/long_prompts.py`. Categoriile sunt scrise în cod de două ori
(`src/router/domain_schema.py` și `research/laya/domain_schema.py`), iar routerul validează
catalogul față de lista din cod.

Pașii planificați:

1. **Categoriile într-un singur fișier** (YAML: nume + descriere pentru etichetare), folosit și
   de harness, și de router; dispare dublura `domain_schema.py`.
2. **Routerul ia lista de categorii din checkpoint** (config-ul salvat la antrenare), nu din cod:
   un clasificator nou = un pin nou (`DOMAIN_REVISION`) + o imagine nouă, fără schimbări de cod.
   `registry check` refuză în continuare categoriile pe care clasificatorul nu le știe.
3. **Harness-ul în repo** (`research/classifier_training/` sau similar, în git, nu ignorat):
   - un fișier de config per rulare: categoriile, sursele de date, câte exemple per categorie,
     hiperparametrii, seed-ul;
   - date: datasetul actual + exemple noi pentru categoria nouă (adnotate de un LLM după
     descrierile din YAML, cu verificare pe un eșantion);
   - antrenare (Laya), apoi evaluare: acuratețe / F1 per categorie, matricea de confuzie,
     holdout-ul existent, prompturi lungi (`long_prompts.py`), comparație cu modelul în producție;
   - **poarta**: nu se publică dacă vreo categorie veche scade sub un prag față de modelul curent;
   - publicare pe Hugging Face (commit nou) + raport în `results/<timestamp>/`.
4. **Integrarea**: pinul nou în `shared/config.py`, CI-ul verifică imaginea (clasificatoarele se
   încarcă, `/v1/route` pe câteva prompturi cunoscute), apoi categoria nouă poate apărea în
   `registry.yaml`.
5. **Complexitatea** separat, cu același harness (etichete low / high; pragul
   `COMPLEXITY_THRESHOLD` recalibrat pe holdout).

Atenție: `session_routing.py` (moștenirea categoriei) și pragurile de încredere / marjă
(`DOMAIN_MIN_CONFIDENCE`, `DOMAIN_MIN_MARGIN`) trebuie reverificate cu mai multe categorii.

## 4. Altele, mai târziu

- Teste de încărcare prin gateway (latență, `max_concurrency` potrivit cu serverele reale).
- Limită globală per model între replici (dacă limita per replică nu ajunge).
