{% extends "base_script.sh" %}
{% block header %}
{% set gpus = operations|map(attribute='directives.ngpu')|sum %}
#!/bin/bash
#SBATCH --job-name="{{ id }}"
{% if partition %}
#SBATCH --partition={{ partition }}
{% endif %}
#SBATCH -t {{ 96|format_timedelta }}
{% if gpus %}
#SBATCH --gres gpu:{{ gpus }}
#SBATCH --exclusive
{% endif %}
{% if job_output %}
#SBATCH --output={{ job_output }}
#SBATCH --error={{ job_output }}
{% endif %}
{% block tasks %}
#SBATCH --ntasks={{ np_global }}
#SBATCH --cpus-per-task={{ operations|map(attribute='directives.ncpu')|sum }}
{% endblock %}
{% endblock %}
