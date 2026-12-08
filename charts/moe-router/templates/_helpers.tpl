{{/* ---------------------------------------------------------------- names and labels */}}

{{/* Prefix of every resource: the release name (e.g. "moe" -> moe-router, moe-postgres). */}}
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

{{/* Selector labels are immutable: name + instance + component.
     Usage: include "moe.selectorLabels" (dict "root" . "component" "router") */}}
{{- define "moe.selectorLabels" -}}
app.kubernetes.io/name: {{ .root.Chart.Name }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/component: {{ .component }}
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

{{/* ---------------------------------------------------------------- what is on */}}

{{/* "true" when the router needs Postgres: keys (issued or trusted) or memory. */}}
{{- define "moe.usesDatabase" -}}
{{- if or (ne .Values.auth.mode "none") .Values.memory.enabled -}}true{{- end -}}
{{- end -}}

{{/* ---------------------------------------------------------------- Postgres */}}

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

{{/* The Secret with POSTGRES_DB / POSTGRES_USER / POSTGRES_PASSWORD (generated or existing). */}}
{{- define "moe.postgres.secretName" -}}
{{- .Values.postgresql.auth.existingSecret | default (printf "%s-postgres" (include "moe.fullname" .)) -}}
{{- end -}}

{{/* ---------------------------------------------------------------- the router's containers */}}

{{/* envFrom of every router container (serve, migrate, index): the settings, the Postgres
     credentials, the secret env. */}}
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

{{/* ---------------------------------------------------------------- secrets */}}

{{/* A password: the explicit value if set; otherwise the one already stored in the Secret
     (helm lookup, so a generated password survives upgrades); otherwise a new random one.
     Changing it here does NOT change it inside a running Postgres: it reads it only when its
     data volume is first initialised. `helm template` / Argo CD can't look up live Secrets and
     generate a new value on every render: use auth.existingSecret there.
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

{{/* ---------------------------------------------------------------- checks */}}

{{/* Fails the render on settings that can't work together. Included by the router Deployment. */}}
{{- define "moe.validate" -}}
{{- if not (has .Values.auth.mode (list "none" "keys" "trusted")) }}
{{- fail (printf "auth.mode %q: none, keys or trusted" .Values.auth.mode) }}
{{- end }}
{{- if and .Values.memory.enabled (eq .Values.auth.mode "none") }}
{{- fail "memory.enabled needs auth.mode keys or trusted: a conversation belongs to a user" }}
{{- end }}
{{- if and .Values.memory.enabled (not .Values.memory.embedding.url) }}
{{- fail "memory.enabled needs memory.embedding.url (an OpenAI-compatible server: POST {url}/embeddings)" }}
{{- end }}
{{- if not .Values.registry.models }}
{{- fail "registry.models is empty: the router needs at least one model" }}
{{- end }}
{{- end -}}
