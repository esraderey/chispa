"""Procesos paralelos para el pod: las CPUs del cpuset, recortadas por la cuota de cgroup (v2 o v1) y a un tope de 24.

En los contenedores de RunPod `nproc` puede devolver las CPUs del host; lanzar un proceso por cada una agota la RAM en el
reagrupado del corpus. Uso: P=$(python3 servidor/cpus.py)
"""
import os


def cpus(tope=24):
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            n = min(n, int(q) // int(per))
    except (OSError, ValueError):
        try:
            q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            per = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if q > 0:
                n = min(n, q // per)
        except (OSError, ValueError):
            pass
    return max(1, min(n, tope))


if __name__ == "__main__":
    print(cpus())
