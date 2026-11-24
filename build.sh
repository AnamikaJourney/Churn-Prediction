#!/usr/bin/env bash
set -o errexit

python manage.py check
python manage.py collectstatic --noinput