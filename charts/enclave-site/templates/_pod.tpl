{{- define "enclave.env" -}}
- {name: ENCLAVE_DATABASE_URL, valueFrom: {secretKeyRef: {name: {{ .Values.secret }}, key: DATABASE_URL}}}
- {name: ENCLAVE_QDRANT_KEY, valueFrom: {secretKeyRef: {name: {{ .Values.secret }}, key: QDRANT_KEY, optional: true}}}
- {name: ENCLAVE_MODEL_KEY, valueFrom: {secretKeyRef: {name: {{ .Values.secret }}, key: MODEL_KEY, optional: true}}}
- {name: ENCLAVE_QDRANT, value: {{ .Values.qdrantUrl | quote }}}
- {name: ENCLAVE_MODEL_URL, value: {{ .Values.modelUrl | quote }}}
- {name: ENCLAVE_MODELS, value: {{ .Values.models | quote }}}
{{- range $name, $value := .Values.env }}
- {name: {{ $name }}, value: {{ $value | quote }}}
{{- end }}
{{- end -}}
{{- define "enclave.hard" -}}
{allowPrivilegeEscalation: false, readOnlyRootFilesystem: true, runAsNonRoot: true, runAsUser: 10001, capabilities: {drop: [ALL]}, seccompProfile: {type: RuntimeDefault}}
{{- end -}}
