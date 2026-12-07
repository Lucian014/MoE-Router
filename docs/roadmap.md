# Planuri de viitor

Notat pe 2026-11-19. Ordinea propusă: ingress → observabilitate → autentificare → interfață; cererile în paralel (§5) după observabilitate, ca efectul să se vadă în grafice; mutarea pe altă infrastructură (§6) la final, după interfață. Interfața are nevoie de autentificare (cont, conversațiile mele) și de metrici (graficele), deci vine ultima. Detaliile RAG rămase deschise sunt în `rag-planv2.md`, secțiunile 8–9.

**Decizie (2026-11-25): de acum, generarea rulează pe vLLM, pe mașina cu A100.** Câte un proces vLLM per model din catalog (`--served-model-name` = `model_id`, `engine: vllm` + `inference_host`), pornite ca procese ale utilizatorului și apelate din cluster printr-un tunel SSH (§6). Măsurătorile de paralelism se fac acolo (§5). Clusterul VirtualBox cu Ollama pe CPU rămâne doar pentru dezvoltare și ca termen de comparație: pe CPU, generările simultane pe modele diferite își împart nucleele și ajung la timeout. Ollama rămâne pentru bge-m3 (embedding-urile serviciului memory).

## 1. Ingress (fără port-forward)

- Clusterul are deja Traefik (implicit în k3s), expus pe 80/443 pe toate nodurile (`192.168.56.101–104`); nodul `k8s-route` are rolul `ingress`.
- De făcut: `charts/moe-router/templates/gateway/ingress.yaml` + `gateway.ingress.{enabled, host, className: traefik}` în values, activat în `values-virtualbox.yaml`; pe stație `192.168.56.103  llm-router` în `/etc/hosts`.
- De verificat: un răspuns lung (până la `rpcTimeoutSeconds: 300`) trece prin Traefik fără timeout.
- Gateway-ul nu are autentificare: ok cât timp e doar pe rețeaua host-only. Înainte de orice expunere mai largă → secțiunea 3 (sau, provizoriu, un middleware `basicAuth` în Traefik).

## 2. Observabilitate: Prometheus + Grafana

- `kube-prometheus-stack` (Prometheus, Grafana, node-exporter, kube-state-metrics) într-un namespace separat (`monitoring`); ~1–2 GB RAM, încape pe `k8s-infra`.
- Fiecare serviciu expune `/metrics` (`prometheus_client`) + un `ServiceMonitor` în chart (opțional, `metrics.enabled`):

| Serviciu | Metrici |
|---|---|
| gateway | cereri pe status, latența cap-coadă, timeout-uri RPC |
| router | decizii pe domeniu / complexitate / model / motiv (`match`, `fallback`…), timpul clasificatorului, retrieval (candidați, fragmente, tokeni de context, ms pe embed / search / rank), erori de retrieval |
| worker | latență, tokeni de intrare / ieșire, tokeni/s, răspunsuri trunchiate, pe model |
| memory | ture indexate, întârzierea indexării, mesaje în DLQ |
| RabbitMQ / Postgres | exporterele lor (lungimea cozilor, conexiuni) |

- Grafana: un dashboard „routing” (ce modele primesc ce), unul „memorie / RAG” (fragmente per cerere, cât de des pragul lasă contextul gol), unul „infrastructură”.
- Atenție la cardinalitate: fără `session_id` / `user_id` ca label.

## 3. Conturi, autentificare și autorizare

**Două lucruri diferite, ambele numite „sesiune”:**

- **Autentificarea** spune *cine* trimite cererea: un cont (`users`), un token de acces JWT scurt (~15 min) și un refresh token (cookie `httpOnly`, rotit, revocabil într-o tabelă). Din JWT rezultă doar `user_id`.
- **Conversația** (tabela `sessions` de acum, cu turele ei) e un fir de discuție. Un utilizator are oricâte. Primește o coloană `user_id` (proprietarul). În interfață și în documentație o numim „conversație”, ca să nu se confunde cu sesiunea de login.

**Cum se leagă:** gateway-ul (singurul punct public) validează JWT-ul → `user_id`; la `session_id` existent verifică `sessions.user_id == user_id`, altfel 404 (nu 403, ca să nu confirme că există); la conversație nouă o creează cu proprietarul. Router-ul și worker-ul nu știu de JWT: primesc `user_id` în mesaj doar ca informație (și pentru metrici agregate).

**Reguli care închid accesul la conversațiile altora:**

- `user_id` vine *numai* din JWT-ul validat, niciodată din corpul cererii; gateway-ul îl pune în mesajul către router / worker.
- `session_id` primit de la client trebuie să existe și să fie al lui; o conversație nouă primește id-ul de la gateway (clientul nu trimite `session_id`), iar worker-ul o creează cu `ensure(session_id, user_id)` (coloana `sessions.user_id` există deja, nefolosită: devine FK spre `users.id`, `NOT NULL` după migrare).
- Orice citire pentru utilizator filtrează în SQL: `WHERE id = :sid AND user_id = :uid` (un singur helper `get_owned_session`), nu „citește, apoi compară” în mai multe locuri.
- Teste: A nu vede / nu continuă conversația lui B (404), userul normal pe `/admin/*` → 403, token expirat → 401.

**Admin vs user:** coloana `users.role` (`user` | `admin`), pusă în JWT; endpoint-urile `/admin/*` cer `admin` (dependency `require_admin`, care recitește rolul din DB la acțiuni de scriere). Adminul schimbă catalogul din `model_registry` (enabled, default, tier, categorie, context), iar router-ul preia singur schimbarea la refresh-ul catalogului. Un model *nou* nu are nevoie de manifest: workerii generici servesc orice model activat din registru; pentru Ollama mai trebuie doar `ollama pull`, pentru vLLM adresa serverului (`inference_host`). Primul admin: creat de jobul de setup din Secret; `register` creează mereu `user`.

**De decis:**

- Implementare proprie (FastAPI + `argon2` pentru parole + `PyJWT`) sau `fastapi-users`; un IdP extern (Keycloak / Authentik, OIDC) e prea mult pentru început.
- Unde e secretul JWT: Secret în chart, ca parola Postgres.
- Roluri: măcar `user` și `admin` (admin: catalogul de modele, toate conversațiile, metricile).
- Gateway-ul are nevoie de acces la Postgres (conturi, lista conversațiilor) — acum vorbește doar cu RabbitMQ.
- Migrare: conversațiile existente rămân fără proprietar (sau ale unui cont `admin`).
- Clienții de test (`rag_eval`, curl) primesc un token de serviciu sau un cont de test.

## 4. Interfața (făcută de mine, simplă)

- Servită de gateway ca fișiere statice pe `/` (același origin: fără CORS, un singur ingress); HTML/JS simplu sau React + Vite, fără server separat.
- **Pagini:** login / cont nou; conversații (listă + chat); pentru admin: catalogul de modele și Grafana.
- **Ce vede userul normal, la fiecare răspuns:** clasificarea (domeniul) și complexitatea, modelul care a răspuns, dacă decizia a fost moștenită din tura anterioară (`inherited`). Vin din răspunsul la `/api/generate` (`routing`) și, pentru istoric, din `turns` (`predicted_domain`, `predicted_complexity`, `effective_domain`, `effective_complexity`, `inherited`, `model_id` — deja salvate de worker). Fără Prometheus și fără grafice pentru user. Detaliile de RAG (fragmente, tokeni de context) rămân doar pentru admin.
- **Ce vede adminul:** Grafana „ca la carte” — dashboard-urile complete din secțiunea 2, servite sub `llm-router/grafana` (același domeniu: `GF_SERVER_ROOT_URL`, `GF_SERVER_SERVE_FROM_SUB_PATH=true`), ca link din interfață sau încorporate (`GF_SECURITY_ALLOW_EMBEDDING=true`, `iframe` cu `d-solo/...`).
- **Protecția Grafana fără al doilea login:** Grafana cu acces anonim `Viewer`, dar în spatele unui middleware Traefik `forwardAuth` care întreabă gateway-ul (`GET /auth/verify?role=admin`) dacă JWT-ul din cookie e al unui admin; altfel 401/403 și cererea nu ajunge la Grafana. (Alternativă: `auth.jwt` nativ în Grafana, cu tokenuri semnate RS256.)
- **Endpoint-uri noi în gateway:** toate sub `/api` (ca paginile interfeței să poată folosi orice altă adresă): `POST /api/auth/register`, `/api/auth/login`, `/api/auth/refresh`, `/api/auth/logout`; `GET /api/conversations`, `GET /api/conversations/{id}` (turele), textele fragmentelor după id; eventual streaming la `/api/generate`. `/health` și `/ready` rămân la rădăcină (probele Kubernetes).
- Atașamentele separate de întrebare se fac odată cu interfața: `rag-planv2.md` §9.1.

## 5. Cereri în paralel

Starea de acum (2026-11-19), pe componente:

| Componentă | Acum | Ce limitează |
|---|---|---|
| gateway | async, RPC cu `correlation_id` → deja multe cereri simultane | nimic important |
| router | `prefetch_count=1` fix în cod (`router.py`), un singur pod | o cerere la un moment dat; clasificatorul rulează în `asyncio.to_thread`, deci un prefetch mai mare ar lucra deja în paralel, dar PyTorch pe CPU concurează pentru aceleași nuclee; `replicas > 1` e blocat de PVC-ul de checkpoint `ReadWriteOnce` |
| worker | generic (un Deployment pentru toate modelele), `WORKER_PREFETCH=1` per model și per pod | o generare per model și per pod la un moment dat |
| Ollama | 1 pod, CPU (`gpu: 0`), fără `OLLAMA_NUM_PARALLEL` | pe CPU, generările paralele își împart nucleele: throughput-ul total crește puțin, latența fiecăreia crește; fiecare slot paralel ține propriul context în memorie |
| memory | `prefetch_count=1` | indexarea e asincronă, deci întârzie doar retrieval-ul turelor foarte recente |

**De făcut:**

- `ROUTER_PREFETCH` (config, nu constantă) + limită de thread-uri PyTorch (`torch.set_num_threads`) ca să nu se calce clasificările între ele; mai multe replici de router: checkpoint-urile în imagine sau PVC `ReadOnlyMany` / descărcate în `emptyDir` de init container.
- Workeri: `prefetch` > 1 doar împreună cu `OLLAMA_NUM_PARALLEL` (altfel cererile stau la coada Ollama, nu în RabbitMQ); scalare pe lungimea cozii (KEDA cu scaler RabbitMQ) pentru modelele folosite des.
- `MEMORY_PREFETCH` configurabil (embedding-urile bge-m3 se pot face în paralel).
- ~~**Aceeași conversație, două cereri simultane**~~ (făcut 2026-11-23): routerul ia conversația (`sessions.busy_request` / `busy_until`, un singur `INSERT ... ON CONFLICT DO UPDATE`, deci corect și cu mai multe replici) înainte să-i citească istoricul; workerul o eliberează după ce salvează tura, iar un eșec în router o eliberează imediat. O cerere trimisă între timp primește 409. `busy_until` = termenul cererii, deci un pod căzut nu blochează conversația mai mult de `RPC_TIMEOUT_SECONDS`.
- ~~Test de încărcare~~ (făcut 2026-11-23): `scripts/load_test/load_test.py` — N utilizatori simultani (`--users 1 2 4 8`), latența p50/p95, throughput, generare vs. așteptare, erori pe status; `--same-conversation` arată 409-urile. De rulat înainte și după fiecare schimbare de mai sus. Limita reală e hardware-ul (CPU pentru Ollama); GPU-ul schimbă complet calculul.

**Măsurat pe CPU (2026-11-23, VirtualBox, Ollama):** un singur model (`qwen2.5:3b`) → ~6–8 cereri/min indiferent de numărul de utilizatori, doar așteptarea crește; modele diferite simultan → 502 la timeout-ul de 240 s al motorului (fiecare `llama-server` folosește toate cele 12 nuclee). Concluzie: paralelismul real se măsoară pe GPU, cu vLLM (decizia de sus).

**Următorii pași, pentru vLLM pe A100:**

1. **Concurența per model în catalog** (de exemplu `concurrency: 16` pentru un model pe vLLM, 1 pentru unul pe CPU) în loc de un singur `WORKER_PREFETCH`: vLLM grupează cererile simultane (continuous batching) doar dacă workerul i le trimite. Plus timeout-ul motorului vLLM (acum 120 s) în config.
2. **Pe A100** (pregătit 2026-11-27, de rulat pe mașină): `values/values-a100.yaml` = catalogul `engine: vllm` + `hf_repo` / `gpu_memory` per model, singura sursă; `scripts/a100/vllm_models.py` pornește din el câte un `vllm serve` per port (pe `127.0.0.1`, pe rând, cu `stop` / `status`) și construiește tunelul (`autossh`, câte un `-L` per model); `skaffold run -p a100`; `vllm_models.py run --ssh ... -- bash scripts/load_test/scenarios.sh` pornește serverele, tunelul și testele, apoi oprește tot (VRAM eliberat), chiar și la eroare / Ctrl-C; pe A100, un timer (`a100.stopAfterHours`) le oprește oricum. Limită de 50% din GPU (`a100.gpuLimit`): 4 modele, fără llama3.2:3b. Toate modelele sunt pe vLLM, deci `worker.prefetch: 16` ajunge pentru primele măsurători; concurența per model (pasul 1) contează doar la un catalog mixt CPU + GPU. Pașii: `scripts/a100/README.md`.
3. **Testul de încărcare** cu 1, 2, 4, 8, 16 utilizatori pe vLLM, comparat cu rezultatele de pe CPU.
4. Opțional: coadă limitată (`x-max-length` → 429) și rutare care ține cont de lungimea cozii, când un model primește mult mai multe cereri decât celelalte.

## 6. Mutarea pe altă infrastructură (după interfață)

**Ținta:** gateway + router (+ Traefik) pe VM-uri separate; Postgres, RabbitMQ și memory pe un nod de infra separat; generarea pe mașina cu A100, prin VPN.

Ce ajută: chart-ul e deja împărțit pe noduri prin `nodeSelector` într-un fișier de values (`values/values-virtualbox.yaml`); pentru noua infrastructură = un `values-<nume>.yaml` nou, cu alte hostname-uri. Catalogul suportă deja motoare externe: `engine: vllm` + `inference_host` (adresa serverului vLLM al modelului).

**Nodul A100 — de lămurit înainte de orice:**

- Mașina e partajată, cu reguli: fără sudo, fără instalări globale, porturi doar pe `127.0.0.1`, serverele oprite când nu sunt folosite. Ca nod Kubernetes (agent k3s, driver/device plugin NVIDIA) ar cere root → posibil doar cu acordul administratorilor.
- **Varianta compatibilă cu regulile (recomandată):** A100 nu intră în cluster; vLLM (și eventual Ollama pentru embedding-uri) rulează ca procese ale utilizatorului, ca la evaluări; workerii din cluster le apelează prin `inference_host`. Legătura: un tunel SSH (`autossh -L`) dintr-un pod / VM al clusterului prin VPN, pentru că porturile sunt doar pe localhost.
- Ce schimbă: un proces vLLM servește un singur model → câte un proces per model din catalog (ales pe 2026-11-25, vezi decizia de sus), cu `--gpu-memory-utilization` împărțit; modelele vin din Hugging Face (BF16 / AWQ), nu GGUF. Catalogul se reface pentru A100 (modele mai mari, `context_window` 32k: aici retrieval-ul ajunge la ~98% gold în context).
- Riscuri: disponibilitatea (mașină partajată, „oprit când nu e folosit” vs. un serviciu 24/7), latența și stabilitatea VPN-ului (timeout-uri + reconectare în worker / tunel), cine pornește serverele după un restart.

**Pași:**

1. VM-urile noi + k3s (control plane, nod gateway/router, nod infra); Traefik + ingress (§1), DNS / `hosts`, TLS (cert-manager) dacă iese din rețeaua locală.
2. Înainte: `runAsUser: 999` pe Postgres / RabbitMQ (§7), ca un kernel nou să nu le mai blocheze.
3. Datele: `pg_dump -Fc` pe vechiul Postgres → `pg_restore` pe cel nou (conturi, conversații, ture, chunk-uri cu embedding-uri, catalog); RabbitMQ nu are date de mutat (cozile se recreează); checkpoint-urile router-ului se descarcă din nou.
4. A100: serverele vLLM + tunelul, catalogul nou cu `engine: vllm`, testat întâi cu un singur model.
5. Prometheus / Grafana (§2) mutate odată cu clusterul; test de încărcare (§5) pe noua infrastructură.
6. Rulare în paralel vechi / nou până la confirmare, apoi oprirea clusterului VirtualBox.

## 7. Infrastructură

- Ollama pe CPU (0.32.15 și 0.40.15) nu oprește `llama-server`-ul unui model reîncărcat: la rotația modelelor memoria doar crește, până la OOMKilled (găsit cu testul de încărcare, 2026-11-23: `ollama ps` = 3 modele, 10 procese, ~20 GB). Evitat fără cod: `ollama.residentModels` ține încărcate toate modelele activate (`OLLAMA_KEEP_ALIVE=-1`), deci nu mai există reîncărcări; fiecare model are `memory` în catalog, iar chart-ul refuză un catalog care nu încape în limita de memorie a Ollama. Pe VirtualBox (20Gi): 5 modele de generare + bge-m3. De verificat la fiecare versiune nouă de Ollama (procesele `llama-server` din pod vs. `ollama ps`).

- `k8s-infra` e fixat pe kernelul 7.0.0-38 (GRUB, după id): pe 7.0.0-42 `gosu` se blochează, iar Postgres și RabbitMQ nu mai pornesc. Soluția durabilă: `securityContext.runAsUser: 999` pe Postgres și RabbitMQ în chart (entrypoint-ul nu mai apelează `gosu`), apoi revenirea la kernelul curent. Și: `Automatic-Reboot "false"` în `unattended-upgrades` pe noduri.

## 8. Clasificatorii (după măsurători)

Notat pe 2026-11-20.

**Prea siguri pe ei (overconfident).** Softmax-ul dă des ~0.92 pentru domeniul câștigător și ~0.01 pentru celelalte, chiar și când promptul e la limită. Pragurile de ambiguitate (`DOMAIN_MIN_CONFIDENCE`, `DOMAIN_MIN_MARGIN`) ajung atunci să se declanșeze rar.

- Întâi se **măsoară calibrarea**: ECE (expected calibration error) și diagrama de fiabilitate pe setul de validare (încrederea prezisă vs. acuratețea reală, pe intervale).
- **Temperature scaling**, fără reantrenare: un singur parametru `T`, ales pe validare, cu `softmax(logits / T)`. Argmax-ul nu se schimbă, deci nici acuratețea, dar probabilitățile devin realiste. `T` poate fi o setare în config, cu valori separate pentru cei doi clasificatori.
- La o reantrenare viitoare: **label smoothing** (de exemplu 0.1) în loss.

**Un singur clasificator în loc de doi.** Ambii folosesc același encoder (ModernBERT, aceeași configurație), deci se poate face un model **multi-task**: un encoder comun cu două capete, domeniu și complexitate.

- Datele **nu** trebuie reetichetate: fiecare exemplu își păstrează eticheta pe care o are, iar loss-ul capului fără etichetă se maschează (sau batch-urile alternează între cele două seturi). Seturile de acum (`laya_data/data/domain`, `.../complexity`) se folosesc așa cum sunt.
- Câștigul: o singură trecere prin encoder per cerere, deci jumătate din timpul clasificării și din memoria router-ului. Cele două decizii pot învăța una de la alta.
- Risc: un cap îl poate strica pe celălalt. Se compară acuratețea fiecărui cap cu modelele separate actuale înainte de înlocuire.

**Prompturi pe mai multe domenii** (de exemplu cod + matematică). Acum, pe prima tură, câștigă domeniul cu probabilitatea cea mai mare, chiar la limită. Ambiguitatea se tratează doar când există istoric (atunci se moștenește).

1. Un set mic de prompturi mixte (30–50): cât de des sunt primele două domenii apropiate.
2. Ambiguu pe prima tură → modelul generalist (`is_default`) sau nivelul `high`, folosind pragurile existente. Are sens după calibrare: abia atunci ambiguitatea se vede în probabilități.
3. Ca extensie: rutare după calitatea așteptată, `scor(m) = Σ_d P(d | prompt) · calitate(m, d)`, cu matricea `calitate(model, domeniu)` din măsurători. Descompunerea promptului cu un LLM (subcereri + combinare) rămâne doar ca idee: e prea scumpă pentru scopul proiectului.
