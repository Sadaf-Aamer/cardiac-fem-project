# Environment

## Hardware (lab PC)
- CPU: Intel Core i9-12900K, 16 cores / 24 threads
- RAM: 128 GB (137,211,752,448 bytes)
- GPU: [full model from `nvidia-smi -L`], 24 GB VRAM (24,564 MiB), 450 W power cap
- GPU driver: 527.56, CUDA 12.0 (older driver: use cu118 or cu121 PyTorch builds later)
- OS: Windows with WSL2 (Ubuntu), Docker Desktop

## Software
- Docker Desktop 4.38.0, Engine 27.5.1
- Docker allocation: 24 CPUs, 62.69 GiB RAM
- Dev Container image: ghcr.io/finsberg/fenicsx-pulse:latest (container OS: Ubuntu 26.04)
- dolfinx 0.11.0.post0
- fenicsx-pulse 0.11.1 (import with `import pulse`; `import fenicsx_pulse` is deprecated)
- VS Code 1.141.0, Dev Containers extension

## Inside the container (verified 14 Oct 2026)
- nproc: 24
- RAM: 62 GiB total, 59 GiB free, 16 GiB swap

## Network notes
- Campus DNS servers: 10.130.0.1, 10.99.0.17, 10.99.0.9
- Campus DNS resolved vscode.download.prss.microsoft.com to 182.176.156.16/17, which did not accept HTTPS.
- System DNS cannot be changed on this machine (permission denied).
- Workaround: pin the download to a working address with curl `--resolve` (see progress log).

## Storage
- Project folder: C:\Users\CITY3\cardiac-fem-project (lab PC only)
- Git: local repository only, no remote configured (`git remote -v` is empty). Nothing is pushed anywhere.
- Backup plan: [private GitHub repo / university storage / USB, decide with professor]

## Remote access
- [How I connect, whether the PC is shared, what happens to jobs on disconnect. Fill in once known.]