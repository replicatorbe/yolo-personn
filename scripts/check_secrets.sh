#!/bin/sh
# Refuse un commit contenant un secret : règles génériques (gitleaks) + valeurs réelles du .env local.
# Activation : git config core.hooksPath .githooks
set -eu
cd "$(git rev-parse --show-toplevel)"

if ! command -v gitleaks >/dev/null 2>&1; then
    echo "gitleaks est requis (https://github.com/gitleaks/gitleaks) : commit refusé." >&2
    exit 1
fi
gitleaks git --staged --redact --no-banner --log-level error .

if git diff --cached --name-only --diff-filter=ACMR | grep -E '(^|/)\.env($|\.)' | grep -qv '\.env\.example$'; then
    echo "Un fichier .env est indexé : commit refusé." >&2
    exit 1
fi

[ -f .env ] || exit 0
while IFS='=' read -r key value || [ -n "$key" ]; do
    case "$key" in
        *PASSWORD | *TOKEN | *SECRET | *KEY | *HOST) ;;
        *) continue ;;
    esac
    case "$value" in '' | localhost | 127.0.0.1) continue ;; esac
    # Seul le nom de la variable est affiché, jamais sa valeur.
    if git grep --cached -qF -e "$value"; then
        echo "La valeur de $key (.env) apparaît dans les fichiers indexés : commit refusé." >&2
        exit 1
    fi
done < .env
