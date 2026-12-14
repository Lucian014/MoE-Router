# Legarea routerului MoE la gateway

Pentru cine administrează gateway-ul (guardrails) și MaaS. Pe scurt: utilizatorii aleg în MaaS
modelul `moe-auto`, iar routerul alege pentru fiecare întrebare modelul potrivit (cod, matematică,
text, ...).

## Cum arată drumul

```
utilizator ──► MaaS ──► gateway (verifică promptul) ──► router MoE ──► modelul ales
              moe-auto                                   alege modelul
```

- Gateway-ul rămâne exact ce e acum: verifică și maschează promptul. Un prompt blocat nu ajunge
  la router.
- Routerul primește cererea deja verificată și o trimite mai departe la un model.
- Pentru utilizator, `moe-auto` e un model ca oricare altul din MaaS.

## Valorile din document

Înlocuiește-le cu ale voastre:

| În document | Ce înseamnă |
|---|---|
| `<ns-modele>` | namespace-ul gateway-ului și al modelelor |
| `<ns-router>` | namespace-ul routerului |
| `<release>` | numele release-ului Helm al routerului (Service-ul lui e `<release>-router`) |
| `<maas-host>` | adresa MaaS |
| `<domeniul-clusterului>` | ce urmează după `apps.` în adresele route-urilor |
| `<subscripția>` / `<politica-subscripției>` | subscripția MaaS în care sunt modelele gateway-ului și politica ei |

## Cine ce face

| | Router | Gateway și MaaS |
|---|---|---|
| Unde | `<ns-router>` | `<ns-modele>`, `models-as-a-service` |
| Ce | `auth.mode: trusted` și NetworkPolicy: primește cereri doar de la podurile gateway-ului | o rută nouă, `moe-auto` în MaaS |
| Chei | nu emite chei: verificarea o fac MaaS și gateway-ul | nicio cheie nouă |

Partea routerului e deja făcută. Mai jos e doar partea gateway-ului și a MaaS.

## Pașii pentru gateway și MaaS

### 1. Ruta spre router (config-ul gateway-ului, `k8s/10-configmap.yaml`)

Sub `models:`, lângă rutele existente:

```yaml
      moe:
        upstream: http://<release>-router.<ns-router>.svc:8080   # fără /v1: gateway-ul îl adaugă
        token_env: MOE_ROUTER_TOKEN
        policy: strict
        model_names: [moe-auto]
        upstream_model: auto
```

- `upstream` e HTTP simplu, în interiorul clusterului, deci nu e nevoie de `verify_tls`.
- `upstream_model: auto` cere routerului să aleagă singur modelul.

### 2. O variabilă pentru ruta de mai sus (`k8s/30-deployment.yaml`)

La `env:` în containerul `gateway`:

```yaml
            - { name: MOE_ROUTER_TOKEN, value: gateway }
```

Gateway-ul trimite `Authorization` doar dacă `token_env` are o valoare, iar routerul refuză
cererile fără acest header. Valoarea poate fi orice, nu e secretă: routerul nu o verifică,
siguranța vine din NetworkPolicy. **Nu folosi `GATEWAY_SA_TOKEN`**: e tokenul cu acces la modele
și nu are de ce să ajungă la router.

### 3. Modelul `moe-auto` în MaaS (`k8s/50-maas.yaml`)

La sfârșitul fișierului, după tiparul modelelor existente:

```yaml
---
apiVersion: inference.opendatahub.io/v1alpha1
kind: ExternalModel
metadata:
  name: moe-auto
  namespace: <ns-modele>
  annotations:
    openshift.io/display-name: MoE Router (alege modelul, cu guardrails)
spec:
  modelName: moe-auto
  externalProviderRefs:
    - ref: { name: ai-gateway-provider }
      apiFormat: openai-chat
      path: /v1/chat/completions
      targetModel: auto
---
apiVersion: maas.opendatahub.io/v1alpha1
kind: MaaSModelRef
metadata:
  name: moe-auto
  namespace: <ns-modele>
  annotations:
    openshift.io/display-name: MoE Router (alege modelul, cu guardrails)
spec:
  modelRef:
    kind: ExternalModel
    name: moe-auto
```

### 4. Aplicarea

Prin `deploy.sh`, nu cu `oc apply` de mână. Scriptul repară și DestinationRule-ul și repornește
`payload-processing`:

```bash
MAAS_APPLY=1 SKIP_BUILD=1 TAG=<tag-ul imaginii gateway-ului de acum> bash deploy.sh
```

### 5. `moe-auto` în subscripție și în politica ei

Fără asta, modelul nu devine `Ready`:

```bash
oc patch maassubscription <subscripția> -n models-as-a-service --type json \
  -p '[{"op":"add","path":"/spec/modelRefs/-","value":{"name":"moe-auto","namespace":"<ns-modele>","tokenRateLimits":[{"limit":10000,"window":"1m"}]}}]'
oc patch maasauthpolicy <politica-subscripției> -n models-as-a-service --type json \
  -p '[{"op":"add","path":"/spec/modelRefs/-","value":{"name":"moe-auto","namespace":"<ns-modele>"}}]'

oc get maasmodelref moe-auto -n <ns-modele> -w      # așteaptă Ready
```

## Verificare

**1. Gateway-ul ajunge la router?** Din podul gateway-ului:

```bash
oc exec -n <ns-modele> deploy/ai-gateway -- python -c \
  "import urllib.request; print(urllib.request.urlopen('http://<release>-router.<ns-router>.svc:8080/health').read())"
```

Trebuie să afișeze `{"status":"ok"}`.

**2. Merge tot drumul?** Cu o cheie MaaS obișnuită:

```bash
curl -s -i https://<maas-host>/v1/chat/completions \
  -H "Authorization: Bearer $MAAS_KEY" -H "Content-Type: application/json" \
  -d '{"model": "moe-auto", "max_tokens": 300,
       "messages": [{"role": "user", "content": "scrie o functie de sortare in python"}]}'
```

În răspuns ar trebui să apară headerele routerului, dacă MaaS le lasă să treacă:

```
x-moe-router-model: ...         modelul ales
x-moe-router-category: coding   ce fel de întrebare a crezut routerul că e
```

Dacă nu apar, uită-te în logul routerului (`oc logs -n <ns-router> deploy/<release>-router`):
- o linie pentru cerere: a ajuns la router, doar că MaaS nu transmite headerele mai departe;
- nicio linie: cererea a ajuns la alt model, vezi [Probleme frecvente](#probleme-frecvente).

**3. Guardrails-urile merg în continuare?** Un prompt care la `worker-gateway` e blocat trebuie
blocat și la `moe-auto`, cu același refuz. Routerul nu îl vede deloc.

## Probleme frecvente

| Ce vezi | De ce | Ce faci |
|---|---|---|
| `moe-auto` nu devine `Ready` | lipsește din subscripție sau din politica ei | pasul 5 |
| `moe-auto` răspunde, dar fără headerele `x-moe-router-*` și nimic în logul routerului | ruta `moe` lipsește sau `model_names` nu conține `moe-auto`, iar gateway-ul trimite cererea la `default_model` (worker) | pasul 1, apoi `oc rollout restart deployment/ai-gateway` |
| `502 upstream error: ConnectError` / `ConnectTimeout` de la gateway | gateway-ul nu ajunge la router: nume greșit de Service, sau NetworkPolicy-ul routerului nu recunoaște podurile | verificarea 1; label-ul podurilor gateway-ului trebuie să fie `app: ai-gateway` |
| `401 no API key` de la router | `MOE_ROUTER_TOKEN` lipsește sau e gol | pasul 2 |
| `503 no model could answer` de la router | routerul nu ajunge la modele | transmite-i administratorului routerului |
| răspunsul se oprește după ~5 minute | `upstream_timeout_s: 300` (gateway) sau timeout-ul routerului, la un răspuns lung fără streaming | `stream: true` în cerere, sau timeout-uri mai mari la amândouă |

## De știut

- **Fără memorie de conversație prin MaaS.** MaaS nu transmite mai departe cine e utilizatorul
  (trimite doar cheia providerului), deci pentru router toți utilizatorii `moe-auto` arată la fel.
  Fiecare cerere e independentă, ca la celelalte modele: istoricul îl trimite clientul în
  `messages`.
- **Prin MaaS trece doar `/v1/chat/completions`.** Streaming-ul (`stream: true`) merge.
- **Gateway-ul scanează doar ultimul mesaj al utilizatorului**, ca acum. Routerul nu adaugă nimic
  ce n-a trecut prin gateway.

## Mai târziu: routerul vorbește direct cu modelele

La început, routerul poate ajunge la modele tot prin MaaS (`worker-gateway`, `leader-gateway`).
Merge, dar fiecare cerere trece de două ori prin gateway și consumă cota unei singure chei MaaS.
Varianta finală e ca routerul să cheme modelele direct, ca gateway-ul. Pentru asta, din
`<ns-modele>` e nevoie de două lucruri:

```bash
# 1. dreptul de a apela modelele, pentru ServiceAccount-ul routerului (ca ai-gateway, `view`)
oc create rolebinding moe-router-view --clusterrole=view \
  --serviceaccount=<ns-router>:<release>-router -n <ns-modele>

# 2. CA-ul ingress-ului, cu care sunt semnate route-urile modelelor (același ca router-ca al gateway-ului)
oc get configmap router-ca -n <ns-modele> -o jsonpath='{.data.ca\.crt}' > ingress-ca.crt
#    fișierul ajunge la administratorul routerului; nu e secret (e un certificat public)
```

Cele două comenzi doar dau voie routerului să cheme modelele direct. Hop-ul redundant prin MaaS
dispare abia după ce administratorul routerului îi schimbă config-ul:

**1. CA-ul în namespace-ul routerului**, din fișierul de mai sus:

```bash
oc create configmap ingress-ca --from-file=ca.crt=ingress-ca.crt -n <ns-router>
```

**2. Values-urile routerului.** `registry` se înlocuiește, iar `extraCA` e nou:

```yaml
registry:
  defaults:
    api_key_file: /var/run/secrets/kubernetes.io/serviceaccount/token   # tokenul SA-ului routerului
    timeout_seconds: 300
  default_model: general
  models:
    - name: general
      url: https://inference.apps.<domeniul-clusterului>/<ns-modele>/worker/v1
      served_name: Worker                          # ID-ul modelului (upstream_model din ruta gateway-ului)
      headers: { x-gateway-model-name: Worker }    # la fel ca gateway-ul: scheduler-ul llm-d îl citește
      categories: [open-qa, brainstorming, creative-writing, text-rewrite, summarization, translation]
    - name: coder
      url: https://inference.apps.<domeniul-clusterului>/<ns-modele>/leader/v1
      served_name: Leader
      headers: { x-gateway-model-name: Leader }
      categories: [coding, math]

extraCA:
  configMap: ingress-ca
```

- `url` nu mai stă în `defaults`, fiindcă fiecare model are adresa lui.
- `api_key_env` dispare: cheia e tokenul ServiceAccount-ului, pus de Kubernetes în pod și
  reînnoit automat.

**3. Upgrade**

```bash
helm upgrade <release> charts/moe-router -f <values-urile routerului> -n <ns-router>
oc rollout status deploy/<release>-router -n <ns-router>
```

**4. Verificare**

```bash
oc exec -n <ns-router> deploy/<release>-router -- python -c "
import urllib.request,json
r=urllib.request.Request('http://127.0.0.1:8080/v1/models',headers={'Authorization':'Bearer test'})
for m in json.load(urllib.request.urlopen(r))['data'][1:]: print(m['id'], m['moe_router']['up'], m['moe_router']['error'])"
```

În modul `trusted`, fiecare valoare nouă din `Authorization` devine un utilizator. Folosește
mereu aceeași valoare (aici `test`), ca să nu se adune utilizatori.

| Rezultat | Ce înseamnă |
|---|---|
| fiecare model `True None` | merge direct, hop-ul a dispărut |
| `403 Forbidden` în `error` | lipsește RoleBinding-ul sau e pe alt ServiceAccount (trebuie `<ns-router>:<release>-router`) |
| `401 Unauthorized` | tokenul nu ajunge: verifică `api_key_file` |
| `CERTIFICATE_VERIFY_FAILED` | lipsește ConfigMap-ul `ingress-ca` sau `extraCA.configMap` din values |

O confirmare suplimentară: după un chat prin `moe-auto`, în logul gateway-ului (linia
`ai-gateway.audit`) apare **o singură** intrare per cerere, cu `"route": "moe"`. Dacă mai apare una
cu ruta unui model, routerul încă trece prin MaaS.

Dacă ceva nu merge, `helm rollback <release> -n <ns-router>` revine la config-ul prin MaaS.

Astfel routerul devine al doilea deținător de `view` pe `<ns-modele>`, pe lângă `ai-gateway`.
Are sens, fiindcă routerul stă în spatele gateway-ului: tot ce ajunge la el a trecut deja prin
guardrails. Dacă documentația gateway-ului spune că `ai-gateway` e singurul deținător, merită
actualizată.
