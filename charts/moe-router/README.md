# charts/moe-router

The MoE Router on Kubernetes / OpenShift: the router Deployment and, optionally, its Postgres and
its embedding server. The models run elsewhere (the company's vLLM, TGI, ... servers); the chart
only points the router at them. Every setting is in `values.yaml`, with comments.

```
gateway (checks the API keys) --> Service moe-router --> pods: python -m moe_router serve
                                    NetworkPolicy:          init: db upgrade; classifiers in the image
                                    only the gateway        ConfigMap moe-registry (the models, live)
                                                        --> Postgres (StatefulSet or external)
                                                        --> embedding server (in the release or elsewhere)
                                                        --> model servers
```

## Install

The least an install needs: the models (`registry.models`), the default model
(`registry.default_model`) and an embedding server: the release's own
(`memory.embedding.server.enabled`, see [below](#the-embedding-server)) or one of yours
(`memory.embedding.url`). The chart has no models of its own. The classifiers are in the image:
a router pod downloads nothing. `examples/maas.yaml` is a complete file for models behind an
OpenAI-compatible gateway with one key. A values file of your own, e.g. `my-values.yaml`:

```yaml
image:
  repository: <internal registry>/moe-router     # or ghcr.io/lucian014/moe-router
  tag: "0.1.0"
registry:
  defaults:
    url: http://vllm.models.svc:8000/v1
    api_key_env: MODELS_API_KEY
  default_model: general                # required: one of the models below (--set registry.default_model=...)
  models:
    - { name: general, served_name: Qwen/Qwen2.5-7B-Instruct, categories: [open-qa, brainstorming, creative-writing, text-rewrite, summarization, translation] }
    - { name: coder, served_name: Qwen/Qwen2.5-Coder-7B-Instruct, categories: [coding, math] }
secretEnv:
  existingSecret: moe-router-env        # keys: MODELS_API_KEY (and EMBEDDING_API_KEY if needed)
memory:
  embedding:
    url: http://bge-m3.models.svc:8000/v1
networkPolicy:
  from:                                 # the gateway's pods / namespace
    - namespaceSelector:
        matchLabels: { kubernetes.io/metadata.name: api-gateway }
```

```bash
oc create secret generic moe-router-env --from-literal=MODELS_API_KEY=...
helm install moe charts/moe-router -f my-values.yaml
oc get pods -l app.kubernetes.io/instance=moe -w      # Running 1/1 = ready
```

`helm template moe charts/moe-router -f my-values.yaml` fails with a message on settings that can't
work (memory without an embedding URL, memory without keys, no models, no default model or one
that isn't in `models`, ...).

## What runs

| | |
|---|---|
| `moe-router` (Deployment) | `serve`; before it the init container `db upgrade` (the schema; every pod runs it, a Postgres lock lets one at a time) |
| `moe-postgres` (StatefulSet) | Postgres 16 + pgvector, one pod, a PVC (`postgresql.enabled=false`: `postgresql.external`) |
| `moe-indexer` (Deployment) | only with `memory.indexer.separate`: indexes the turns away from the router pods |
| `moe-embeddings` (Deployment) | only with `memory.embedding.server.enabled`: bge-m3 on CPU, a PVC with the downloaded model |
| `moe-router` (ServiceAccount) | the router's and the indexer's (`serviceAccount`): its token can authenticate them to the models |
| `moe-registry` (ConfigMap) | `registry` from the values, mounted as a directory: re-read live |
| `moe-config` (ConfigMap) | the settings as env vars (+ `env`) |
| NetworkPolicies | the router: only `networkPolicy.from`; Postgres, the embedding server: only the router and the indexer |
| Route / Ingress | off by default (`route.enabled`, `ingress.enabled`) |

Probes: startup = `/health` (the port opens once the classifiers are loaded; up to
`startupSeconds`), liveness = `/health`, readiness = `/ready` (registry, classifiers, Postgres).
On SIGTERM a pod stops taking requests and finishes the running ones, streams included, for up to
`shutdownGraceSeconds`.

## Adding a model

An entry in `registry.models` and `helm upgrade`: the ConfigMap changes, the kubelet updates the
file in the pods (within about a minute) and the router re-reads it; no restart. Or directly:
`oc edit configmap moe-registry` (the next `helm upgrade` puts the values back). An invalid
catalog is refused by the router (logged, `/ready` shows `registry_error`) and the previous one
kept. Check a catalog before: `python -m moe_router registry check registry.yaml --probe`.

## Models on OpenShift AI in the same cluster

Models deployed as LLMInferenceServices are reached on their route,
`https://inference.apps.<cluster domain>/<namespace>/<model>/v1`, which wants a Kubernetes token
allowed in the models' namespace and is signed by the cluster's ingress CA. The router's
ServiceAccount token does it, mounted in the pods and renewed by Kubernetes; no Secret needed:

```yaml
registry:
  defaults:
    api_key_file: /var/run/secrets/kubernetes.io/serviceaccount/token
  default_model: worker
  models:
    - name: worker
      url: https://inference.apps.<cluster domain>/<namespace>/worker/v1
      served_name: Worker                          # the model id there
      headers: { x-gateway-model-name: Worker }    # llm-d's scheduler reads it before the body
      categories: [open-qa, brainstorming, creative-writing, text-rewrite, summarization, translation]
extraCA:
  configMap: ingress-ca
```

```bash
# the ingress CA, in the release's namespace (an admin, or whoever has it, e.g. a ConfigMap next to the models)
oc create configmap ingress-ca --from-file=ca.crt=ingress-ca.crt
# someone with rights in the models' namespace: let the router's ServiceAccount call them
oc create rolebinding moe-router-view --clusterrole=view \
  --serviceaccount=<release namespace>:<release>-router -n <models namespace>
```

Without the CA the health check reports a certificate error (`/ready`); without the RoleBinding, 403.

## Users (auth.mode)

- `trusted` (default): the API keys are issued and checked by the gateway in front (OpenShift);
  the router accepts whatever key arrives and gives each key its own user and conversations. Only
  safe when nothing else can reach the router: `networkPolicy.enabled` with `from` = the gateway,
  no Route of its own. The gateway must pass the `Authorization` header on unchanged.
- `keys`: the router issues the keys:
  `oc exec deploy/moe-router -- python -m moe_router keys create ana` (printed once).
- `none`: no keys, no memory (`memory.enabled=false`).

## The classifiers

Public on Hugging Face (`Lucian04/laya-domain-v4`, `Lucian04/laya-complexity-v2`) and inside the
image (~1.3 GB), at the commits pinned in `src/shared/config.py` (`DOMAIN_REVISION`,
`COMPLEXITY_REVISION`): every pod has the same weights and needs no internet. A new classifier
version = a new pin and a new image. To try other weights without one: `classifiers.existingClaim`,
a PVC holding `laya-domain-v4/` and `laya-complexity-v2/` (ReadWriteMany for several replicas),
mounted at `/checkpoints`, where the router looks first.

## The embedding server

Memory needs embeddings: an OpenAI-compatible `POST {url}/embeddings` returning 1024 dimensions
(bge-m3; the `chunks` column is that size). Either `memory.embedding.url` points at a server you
already have, or the release runs its own:

```yaml
memory:
  embedding:
    server:
      enabled: true          # leave memory.embedding.url empty: the router gets the release's URL
```

That is `moe-embeddings`: [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference)
serving `BAAI/bge-m3` on CPU, no GPU needed. Measured on 2 CPUs: ~3.4 GB RAM, a query (one per
message) ~50 ms, a turn's chunks a few seconds (indexed in the background, after the answer).

- The first start downloads the model from Hugging Face (~2.3 GB, so the pod needs access to
  huggingface.co) into a PVC (`server.persistence`); later starts read it from there. Until it is
  ready, conversations answer without retrieved memory and their turns are not indexed:
  `python -m moe_router index --reindex` in a router pod afterwards.
- `server.maxBatchTokens: 2048` keeps start-up memory low (the default 16384 needs >8 GB).
- Off OpenShift: `server.podSecurityContext.runAsUser: 1001`. The image has no user of its own,
  and `runAsNonRoot` refuses root.

## Upgrades

`helm upgrade moe charts/moe-router -f my-values.yaml`: the init container migrates the schema
before the new pods start (the old pods keep working: migrations only add). The Postgres password
generated at install is kept across upgrades (`helm lookup`); with Argo CD / `helm template`, give
`postgresql.auth.existingSecret` instead.

## CI

`ci/ci-values.yaml` + `ci/smoke-test.sh`: the `chart-install` job of `.github/workflows/ci.yml`
installs the chart on kind with the image of the commit and checks migrations, classifiers, keys
and conversations (no model servers there); then a `helm upgrade` and the same checks again. `chart-lint` renders several setups and validates them
against the Kubernetes schemas.
