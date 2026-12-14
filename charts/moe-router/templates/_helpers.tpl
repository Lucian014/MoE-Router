{{/* The release name: resources are <release>-router, <release>-postgres, ... */}}
{{- define "moe.fullname" -}}
{{- .Release.Name | trunc 40 | trimSuffix "-" -}}
{{- end -}}

{{- define "moe.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{/* Immutable once deployed. Usage: include "moe.selectorLabels" (dict "root" . "component" "router") */}}
{{- define "moe.selectorLabels" -}}
app.kubernetes.io/name: {{ .root.Chart.Name }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/component: {{ .component }}
{{- end -}}

{{- define "moe.serviceAccountName" -}}
{{- if .Values.serviceAccount.create -}}
{{ .Values.serviceAccount.name | default (printf "%s-router" (include "moe.fullname" .)) }}
{{- else -}}
{{ .Values.serviceAccount.name | default "default" }}
{{- end -}}
{{- end -}}

{{/* The extra CA's mount and volume (router, indexer), when extraCA.configMap is set. */}}
{{- define "moe.extraCA.mount" -}}
- name: extra-ca
  mountPath: /etc/moe-ca
  readOnly: true
{{- end -}}

{{- define "moe.extraCA.volume" -}}
- name: extra-ca
  configMap:
    name: {{ .Values.extraCA.configMap }}
    items:
      - key: {{ .Values.extraCA.key }}
        path: ca.crt
{{- end -}}

{{- define "moe.image" -}}
{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}
{{- end -}}

{{- define "moe.imagePullSecrets" -}}
{{- with .Values.imagePullSecrets }}
imagePullSecrets:
{{- range . }}
  - name: {{ . }}
{{- end }}
{{- end }}
{{- end -}}

{{/* Usage: include "moe.storageClass" .Values.postgresql.persistence */}}
{{- define "moe.storageClass" -}}
{{- with .storageClass }}
storageClassName: {{ . | quote }}
{{- end }}
{{- end -}}

{{/* "true" (else "") when the router needs Postgres. */}}
{{- define "moe.usesDatabase" -}}
{{- if or (ne .Values.auth.mode "none") .Values.memory.enabled -}}true{{- end -}}
{{- end -}}

{{- define "moe.postgres.host" -}}
{{- if .Values.postgresql.enabled -}}
{{ include "moe.fullname" . }}-postgres
{{- else -}}
{{ required "postgresql.external.host is required when postgresql.enabled=false" .Values.postgresql.external.host }}
{{- end -}}
{{- end -}}

{{- define "moe.postgres.port" -}}
{{- if .Values.postgresql.enabled -}}5432{{- else -}}{{ .Values.postgresql.external.port }}{{- end -}}
{{- end -}}

{{/* "true" (else "") when the release runs its own embedding server. */}}
{{- define "moe.embeddings.enabled" -}}
{{- if and .Values.memory.enabled .Values.memory.embedding.server.enabled -}}true{{- end -}}
{{- end -}}

{{- define "moe.embeddings.url" -}}
{{- if include "moe.embeddings.enabled" . -}}
http://{{ include "moe.fullname" . }}-embeddings:8080/v1
{{- else -}}
{{ .Values.memory.embedding.url }}
{{- end -}}
{{- end -}}

{{- define "moe.postgres.secretName" -}}
{{- .Values.postgresql.auth.existingSecret | default (printf "%s-postgres" (include "moe.fullname" .)) -}}
{{- end -}}

{{/* Shared by the serve, migrate and index containers. */}}
{{- define "moe.envFrom" -}}
- configMapRef:
    name: {{ include "moe.fullname" . }}-config
{{- if include "moe.usesDatabase" . }}
- secretRef:
    name: {{ include "moe.postgres.secretName" . }}
{{- end }}
{{- if .Values.secretEnv.existingSecret }}
- secretRef:
    name: {{ .Values.secretEnv.existingSecret }}
{{- else if .Values.secretEnv.values }}
- secretRef:
    name: {{ include "moe.fullname" . }}-env
{{- end }}
{{- end -}}

{{/* The given value, else the one already in the Secret (lookup: survives upgrades), else random.
     Postgres reads it only when its volume is first initialised. `helm template` / Argo CD can't
     lookup and regenerate it on every render: use existingSecret there.
     Usage: include "moe.password" (dict "root" . "secret" "<name>" "key" "<key>" "value" ...) */}}
{{- define "moe.password" -}}
{{- $existing := lookup "v1" "Secret" .root.Release.Namespace .secret -}}
{{- if .value -}}
{{ .value | b64enc }}
{{- else if and $existing $existing.data (hasKey $existing.data .key) -}}
{{ index $existing.data .key }}
{{- else -}}
{{ randAlphaNum 32 | b64enc }}
{{- end -}}
{{- end -}}

{{/* Fails the render on incompatible settings. Included by the router Deployment. */}}
{{- define "moe.validate" -}}
{{- if not (has .Values.auth.mode (list "none" "keys" "trusted")) }}
{{- fail (printf "auth.mode %q: none, keys or trusted" .Values.auth.mode) }}
{{- end }}
{{- if and .Values.memory.enabled (eq .Values.auth.mode "none") }}
{{- fail "memory.enabled needs auth.mode keys or trusted: a conversation belongs to a user" }}
{{- end }}
{{- if .Values.memory.enabled }}
{{- $emb := .Values.memory.embedding }}
{{- if and $emb.server.enabled $emb.url }}
{{- fail "memory.embedding: server.enabled or url, not both (with server.enabled the URL is the release's own)" }}
{{- else if not (or $emb.server.enabled $emb.url) }}
{{- fail "memory.enabled needs an embedding server: memory.embedding.server.enabled=true (one in this release) or memory.embedding.url (an OpenAI-compatible server: POST {url}/embeddings)" }}
{{- end }}
{{- end }}
{{- if not .Values.registry.models }}
{{- fail "registry.models is empty: the router needs at least one model" }}
{{- end }}
{{- $names := list }}
{{- range .Values.registry.models }}{{ $names = append $names .name }}{{ end }}
{{- if not .Values.registry.default_model }}
{{- fail (printf "registry.default_model is required: the model that answers when routing finds none, one of %s (e.g. --set registry.default_model=%s)" (join ", " $names) (first $names)) }}
{{- else if not (has .Values.registry.default_model $names) }}
{{- fail (printf "registry.default_model %q is not one of registry.models: %s" .Values.registry.default_model (join ", " $names)) }}
{{- end }}
{{- end -}}
